#!/usr/bin/env bash

set +x
set -euo pipefail
umask 077

# ==================== Functions ====================

log() {
    printf '[INFO] %s\n' "$*"
}

warn() {
    printf '[WARN] %s\n' "$*" >&2
}

error() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

exists() {
    [[ -e "$1" || -L "$1" ]]
}

# ==================== Arguments ====================

TARGET="${1:-opencode}"

[[ "$TARGET" == "opencode" ]] \
    || error "Unsupported target: $TARGET"

for cmd in curl jq flock mktemp cmp; do
    command -v "$cmd" >/dev/null 2>&1 \
        || error "Missing dependency: $cmd"
done

# ==================== Validate API ====================

: "${OPENAI_BASE_URL:?OPENAI_BASE_URL is required}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is required}"

BASE_URL="$OPENAI_BASE_URL"

while [[ "$BASE_URL" == */ ]]; do
    BASE_URL="${BASE_URL%/}"
done

URL_PATTERN='^https?://([a-zA-Z0-9]+([.-][a-zA-Z0-9]+)*)(:([0-9]{1,5}))?(/[a-zA-Z0-9._~%/-]*)?$'

[[ "$BASE_URL" =~ $URL_PATTERN ]] \
    || error "Invalid OPENAI_BASE_URL"

PORT="${BASH_REMATCH[4]}"

if [[ -n "$PORT" ]]; then
    (( 10#$PORT >= 1 && 10#$PORT <= 65535 )) \
        || error "Invalid URL port"
fi

[[ ! "$OPENAI_API_KEY" =~ [[:space:][:cntrl:]] ]] \
    || error "Invalid API key"

export OPENAI_API_KEY

if [[ "$BASE_URL" == http://* ]]; then
    warn "HTTP connection is not encrypted"
fi

# ==================== Discover Models ====================

log "Discovering models from $BASE_URL/models"

RESPONSE="$(
    printf 'Authorization: Bearer %s\n' "$OPENAI_API_KEY" |
        curl --disable -fsS \
            --connect-timeout 10 \
            --max-time 30 \
            -H @- \
            "$BASE_URL/models"
)" || error "Failed to fetch models"

MODELS="$(
    jq -ce -s '
        if length != 1 then
            error("Invalid response")
        else
            .[0]
        end
        | .data
        | if type != "array" or length == 0 then
            error("Empty or invalid model list")
          else
            .
          end
        | map(
            .id
            | if type == "string" and length > 0 then
                .
              else
                error("Invalid model ID")
              end
          )
        | unique
        | map({key: ., value: {name: .}})
        | from_entries
    ' <<< "$RESPONSE"
)" || error "Failed to parse model list"

log "Discovered $(jq 'length' <<< "$MODELS") models"

# ==================== Configuration Paths ====================

CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
CONFIG_FILE="$CONFIG_DIR/opencode.json"

mkdir -p "$CONFIG_DIR"

[[ ! -L "$CONFIG_DIR/.set-api.lock" ]] \
    || error "Unexpected lock file symbolic link"

exec 9>>"$CONFIG_DIR/.set-api.lock"

flock -n 9 \
    || error "Another set_api.sh is running"

if exists "$CONFIG_DIR/config.json"; then
    error "Legacy config.json detected; migrate manually"
fi

if exists "$CONFIG_DIR/opencode.jsonc"; then

    if exists "$CONFIG_FILE"; then
        error "Both opencode.json and opencode.jsonc exist"
    fi

    CONFIG_FILE="$CONFIG_DIR/opencode.jsonc"
fi

# ==================== Read Existing Config ====================

TMP_CONFIG=""
SNAPSHOT=""

cleanup() {
    [[ -z "$TMP_CONFIG" ]] || rm -f -- "$TMP_CONFIG"
    [[ -z "$SNAPSHOT" ]] || rm -f -- "$SNAPSHOT"
}

trap cleanup EXIT

if exists "$CONFIG_FILE"; then

    [[ -f "$CONFIG_FILE" && ! -L "$CONFIG_FILE" ]] \
        || error "Invalid configuration file"

    SNAPSHOT="$(mktemp "$CONFIG_DIR/.snapshot.XXXXXXXX")"

    cat "$CONFIG_FILE" > "$SNAPSHOT"

    CONFIG="$(
        jq -ce -s '
            if length == 1 and (.[0] | type == "object")
            then .[0]
            else error("Invalid configuration")
            end
        ' "$SNAPSHOT"
    )" || error "Configuration is not strict JSON"

    log "Updating existing configuration"

else

    CONFIG='{"$schema":"https://opencode.ai/config.json"}'

    log "Creating new configuration"
fi

# ==================== Detect Configuration Format ====================

HAS_V1="$(jq 'has("provider")' <<< "$CONFIG")"
HAS_V2="$(jq 'has("providers")' <<< "$CONFIG")"

if [[ "$HAS_V1" == true && "$HAS_V2" == true ]]; then
    error "Mixed V1/V2 configuration"
fi

if [[ "$HAS_V1" == true ]]; then
    DETECTED_MAJOR=1
elif [[ "$HAS_V2" == true ]]; then
    DETECTED_MAJOR=2
else
    DETECTED_MAJOR=""
fi

MAJOR="${OPENCODE_MAJOR:-${DETECTED_MAJOR:-2}}"

if [[ -n "$DETECTED_MAJOR" && \
      "$MAJOR" != "$DETECTED_MAJOR" ]]; then
    error "OpenCode version conflicts with existing configuration"
fi

case "$MAJOR" in
    1)
        PROVIDER_FIELD="provider"
        OPTIONS_FIELD="options"
        PACKAGE_FIELD="npm"
        PACKAGE="@ai-sdk/openai-compatible"
        ;;
    2)
        PROVIDER_FIELD="providers"
        OPTIONS_FIELD="settings"
        PACKAGE_FIELD="package"
        PACKAGE="@opencode/ai/providers/openai-compatible"
        ;;
    *)
        error "Unsupported OpenCode version: $MAJOR"
        ;;
esac

log "Using OpenCode V$MAJOR configuration format"

# ==================== Update Provider ====================

TMP_CONFIG="$(mktemp "$CONFIG_DIR/.set-api.XXXXXXXX")"

jq -e \
    --arg provider_field "$PROVIDER_FIELD" \
    --arg options_field "$OPTIONS_FIELD" \
    --arg package_field "$PACKAGE_FIELD" \
    --arg package "$PACKAGE" \
    --arg url "$BASE_URL" \
    --argjson discovered "$MODELS" \
    '
    def object_or_empty:
        if . == null then {}
        elif type == "object" then .
        else error("Expected an object")
        end;

    .[$provider_field] |= object_or_empty

    | .[$provider_field].internal |= (
        object_or_empty

        | if has($package_field)
             and .[$package_field] != $package
          then error("Incompatible internal provider package")
          else .
          end

        | .name //= "Internal LLM Gateway"
        | .[$package_field] = $package

        | .[$options_field] |= object_or_empty
        | .[$options_field].baseURL = $url
        | .[$options_field].apiKey = env.OPENAI_API_KEY

        | .models |= object_or_empty

        # Preserve existing model settings.
        | .models = ($discovered + .models)
    )
    ' <<< "$CONFIG" > "$TMP_CONFIG" \
    || error "Failed to update provider"

chmod 600 "$TMP_CONFIG"

# ==================== Backup and Commit ====================

if [[ -n "$SNAPSHOT" ]]; then

    [[ -f "$CONFIG_FILE" && ! -L "$CONFIG_FILE" ]] \
        || error "Configuration changed during update"

    cmp -s "$CONFIG_FILE" "$SNAPSHOT" \
        || error "Configuration changed during update"

    BACKUP="$(mktemp "$CONFIG_FILE.bak.XXXXXXXX")"

    cat "$SNAPSHOT" > "$BACKUP"
    chmod 600 "$BACKUP"

    log "Backup: $BACKUP"

else

    if exists "$CONFIG_FILE"; then
        error "Configuration appeared during update"
    fi
fi

mv -fT -- "$TMP_CONFIG" "$CONFIG_FILE"

TMP_CONFIG=""

# ==================== Summary ====================

echo
log "Configuration completed"
log "Config: $CONFIG_FILE"
log "Provider: internal"
log "API URL: $BASE_URL"
log "API Key: ********"
log "Default model: unchanged"

echo
echo "Discovered models:"

jq -r 'keys[] | "  internal/" + .' <<< "$MODELS"

STALE_MODELS="$(
    jq -r \
        --arg field "$PROVIDER_FIELD" \
        --argjson discovered "$MODELS" \
        '
        .[$field].internal.models
        | keys[]
        | select(. as $id | $discovered | has($id) | not)
        ' "$CONFIG_FILE"
)"

if [[ -n "$STALE_MODELS" ]]; then
    echo
    warn "Existing models not returned by API (retained):"
    printf '%s\n' "$STALE_MODELS" >&2
fi

echo
log "Start: opencode"
log "List models: opencode models internal"
