# Locale & PATH
export LANG=${LANG:-en_GB.UTF-8}
export LC_ALL=${LC_ALL:-en_GB.UTF-8}
export COLORTERM=${COLORTERM:-truecolor}
export PATH="$HOME/.local/bin:$PATH"

# Never try to spawn a GUI terminal on a headless box
unset TERMINAL

# ---- Completion (must come first for compdef users) ----
autoload -Uz compinit
zmodload zsh/complist 2>/dev/null
compinit -d ~/.zcompdump

# ---- Tools ----
# zoxide (`z` / `zi`)
if command -v zoxide >/dev/null 2>&1; then
  eval "$(zoxide init zsh)"
fi

# uv (Python) completions
if command -v uv >/dev/null 2>&1; then
  eval "$(uv generate-shell-completion zsh)"
fi

# fzf completions & keybindings (Debian/RPi OS paths)
[[ -f /usr/share/doc/fzf/examples/completion.zsh ]] && source /usr/share/doc/fzf/examples/completion.zsh
[[ -f /usr/share/doc/fzf/examples/key-bindings.zsh ]] && source /usr/share/doc/fzf/examples/key-bindings.zsh

# Autosuggestions & syntax highlighting
[[ -f /usr/share/zsh-autosuggestions/zsh-autosuggestions.zsh ]] && source /usr/share/zsh-autosuggestions/zsh-autosuggestions.zsh
[[ -f /usr/share/zsh-syntax-highlighting/zsh-syntax-highlighting.zsh ]] && source /usr/share/zsh-syntax-highlighting/zsh-syntax-highlighting.zsh

# ---- Prompt (ASCII-only, colored) ----
autoload -Uz colors && colors
setopt PROMPT_SUBST
PROMPT='%F{cyan}%n@%m%f:%F{yellow}%~%f$ '
RPROMPT=''
export PS2='dquote> '

# ---- History & quality-of-life ----
HISTFILE=$HOME/.zsh_history
HISTSIZE=50000
SAVEHIST=50000
setopt INC_APPEND_HISTORY SHARE_HISTORY HIST_IGNORE_ALL_DUPS HIST_VERIFY
setopt EXTENDED_GLOB
