# Documentação

## Segurança

Nunca versionar credenciais, arquivos .env reais, dados pessoais ou materiais sem autorização. O .gitignore não remove arquivos já rastreados. Revisar o diff antes de cada commit.

## Sincronização local

No PowerShell, na pasta do projeto, execute `git status`, `git remote -v` e confirme o remoto POS-EIA. Com a árvore limpa, execute `git fetch origin` e `git switch --track origin/estrutura-inicial` (se a branch local ainda não existir). Não use force push.
