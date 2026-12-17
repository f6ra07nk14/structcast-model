#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$HOME/.codex"
mkdir -p "$HOME/.claude"
mkdir -p "$HOME/.pi"
mkdir -p "$HOME/.cache/uv"
mkdir -p "$HOME/.local/bin"
mkdir -p "$HOME/.gemini/config"
mkdir -p .claude
mkdir -p /commandhistory

touch /commandhistory/.bash_history
git config --global http.sslVerify false

# The feature's socat proxy closes a foreground attach stream 0.5 s after the
# client half-closes it. Use the host socket as the default Docker CLI context.
# DOCKER_CONTEXT or --context still selects a remote context. `sudo docker`
# (root's config, no stored context) and
# `docker -H unix:///var/run/docker.sock` still go through the proxy and keep
# that 0.5 s limit.
docker_context="cot-distillation-host"
docker_host="unix:///var/run/docker-host.sock"
if ! stored_host="$(docker context inspect --format '{{.Endpoints.docker.Host}}' "$docker_context" 2>/dev/null)"; then
  docker context create "$docker_context" --docker "host=$docker_host" >/dev/null
elif [ "$stored_host" != "$docker_host" ]; then
  docker context update "$docker_context" --docker "host=$docker_host" >/dev/null
fi
docker context use "$docker_context" >/dev/null

if [ -d "$HOME/.claude.json" ]; then
  echo "$HOME/.claude.json is a directory. Ensure the host ~/.claude.json exists as a file before rebuilding." >&2
  exit 1
fi

if ! grep -q "HISTFILE=/commandhistory/.bash_history" "$HOME/.bashrc"; then
  cat >> "$HOME/.bashrc" <<'EOF'

# Persist shell history across devcontainer rebuilds.
export HISTFILE=/commandhistory/.bash_history
export HISTSIZE=10000
export HISTFILESIZE=20000
shopt -s histappend
PROMPT_COMMAND="history -a; history -c; history -r; ${PROMPT_COMMAND:-}"
EOF
fi

if ! grep -q "alias codex=" "$HOME/.bashrc"; then
  cat >> "$HOME/.bashrc" <<'EOF'

# Default codex to full access inside this container. Interactive shells only:
# scripts and the Claude codex plugin invoke the real binary unmodified, and
# the host's shared ~/.codex/config.toml is untouched.
alias codex='codex --sandbox danger-full-access --ask-for-approval never'
alias codex-safe='command codex --sandbox workspace-write --ask-for-approval on-request'
EOF
fi

if ! codex --version >/dev/null 2>&1; then
  echo "Codex CLI is not runnable. Rebuild the devcontainer image to reinstall it." >&2
  exit 1
fi

if [ -f "pyproject.toml" ]; then
  echo "pyproject.toml found. Running uv sync..."
  uv sync
else
  echo "No pyproject.toml found. Skipping uv sync."
fi

if command -v rtk >/dev/null 2>&1; then
  rtk telemetry disable || echo "Warning: rtk telemetry disable failed; continuing."
  rtk init -g --auto-patch || echo "Warning: rtk auto-patch init failed; continuing."
  rtk init -g --codex || echo "Warning: rtk Codex init failed; continuing."
  rtk init -g --copilot || echo "Warning: rtk Copilot init failed; continuing."
else
  echo "rtk not found. Skipping rtk initialization."
fi

# Expose the project's agent-agnostic skills (.agents/skills, versioned with the
# repo) to Claude Code's skill loader, which only looks under <repo>/.claude/skills.
# This is a project-local path (workspaceFolder), unrelated to $CLAUDE_HOME.
# It must be (re)created here rather than in the Dockerfile because the repo
# isn't checked out/mounted yet at image build time.
if [ -L .claude/skills ]; then
  if [ "$(readlink .claude/skills)" != "../.agents/skills" ]; then
    ln -sfn ../.agents/skills .claude/skills
  fi
elif [ ! -e .claude/skills ]; then
  ln -s ../.agents/skills .claude/skills
fi

# Default Claude Code to bypassing permission prompts (equivalent to running
# with --dangerously-skip-permissions), matching the trust level codex gets via
# the codex-full alias. Written to the project-level settings file, NOT the
# user-level ~/.claude/settings.json: ~/.claude is bind-mounted from the host,
# and a user-level default would silently disable permission prompts for every
# project on the host. skipDangerousModePermissionPrompt suppresses the
# one-time acceptance prompt so fresh containers work without interaction.
# Re-running post-create re-asserts these two keys but preserves everything
# else in the file.
CLAUDE_SETTINGS=".claude/settings.json"
if [ ! -s "$CLAUDE_SETTINGS" ]; then
  printf '{}\n' > "$CLAUDE_SETTINGS"
fi
if command -v jq >/dev/null 2>&1; then
  CLAUDE_SETTINGS_TMP="$(mktemp)"
  if jq '.permissions.defaultMode = "bypassPermissions" | .skipDangerousModePermissionPrompt = true' \
    "$CLAUDE_SETTINGS" > "$CLAUDE_SETTINGS_TMP"; then
    mv "$CLAUDE_SETTINGS_TMP" "$CLAUDE_SETTINGS"
    echo "Claude Code set to bypass permission prompts by default."
  else
    rm -f "$CLAUDE_SETTINGS_TMP"
    echo "Warning: could not update $CLAUDE_SETTINGS (invalid JSON?); continuing."
  fi
else
  echo "Warning: jq not found; skipping Claude permission defaults."
fi

# Wire Claude Code plugins via the official plugin marketplace. $CLAUDE_HOME is
# bind-mounted from the host's ~/.claude, so plugin state is intentionally
# shared with the host and survives rebuilds.
claude plugin marketplace add DietrichGebert/ponytail && claude plugin install ponytail@ponytail
claude plugin marketplace add JuliusBrussee/caveman && claude plugin install caveman@caveman
# claude plugin marketplace add openai/codex-plugin-cc && claude plugin install codex@openai-codex
npm install -g --ignore-scripts @earendil-works/pi-coding-agent
pi install git:github.com/DietrichGebert/ponytail -a
pi install npm:pi-subagents -a
pi install npm:@quintinshaw/pi-dynamic-workflows -a
pi install npm:pi-web-access -a
pi install npm:pi-powerline-footer -a

# Install session integrations after persistent user configuration is mounted.
# These commands update the host-shared hook settings for each agent.
herdr integration install codex
herdr integration install claude
herdr integration install antigravity-cli
herdr integration install pi
herdr integration status

# Give each agent the Herdr skill so they can address each other by name
# (herdr agent prompt <name> ...). `herdr --skill` emits the SKILL.md for the
# installed herdr version, so this re-syncs on every rebuild. These dirs are
# host bind-mounts for claude/codex, so the skill lands on the host too.
for skill_dir in "$HOME/.claude/skills" "$HOME/.codex/skills" "$HOME/.gemini/config/skills" "$HOME/.pi/skills/"; do
  mkdir -p "$skill_dir/herdr"
  # Write via temp file: a plain redirect would truncate a good SKILL.md into an
  # empty one if `herdr --skill` failed.
  if herdr --skill > "$skill_dir/herdr/SKILL.md.tmp"; then
    mv "$skill_dir/herdr/SKILL.md.tmp" "$skill_dir/herdr/SKILL.md"
  else
    rm -f "$skill_dir/herdr/SKILL.md.tmp"
    echo "Warning: could not write $skill_dir/herdr/SKILL.md; continuing."
  fi
done

# Install the Herdr launchers from .devcontainer/. They are NOT run here:
# post-create runs headless with no Herdr session, and starting fifteen agents
# is a deliberate, billable act. Run them by hand from inside a Herdr pane:
#   clean_herdr   # close every other tab in the current workspace
#   herdr_crew    # spawn the standard crew
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
install -m 755 "$SCRIPT_DIR/clean_herdr" "$SCRIPT_DIR/herdr_crew" "$HOME/.local/bin/"

echo "Devcontainer post-create setup complete."
claude --version
codex --version
agy --version
herdr --version
pi --version
rtk --version
