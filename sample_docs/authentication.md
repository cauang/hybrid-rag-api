# Autenticacao e Chaves de API

## Tokens Bearer e JWT
Todas as requisicoes para a API da NimbusCloud exigem o cabecalho `Authorization: Bearer <token>`.
Tokens JWT expiram em 60 minutos. Para renovar sem novo login, chame `POST /auth/refresh` usando o refresh token valido por 7 dias.

## Chaves de API para Integracoes
Voce pode gerar chaves de API de longa duracao no painel em **Configuracoes > Seguranca > Chaves de API**.
Cada chave aceita escopos especificos (`read:projects`, `write:deployments`, `admin:billing`). Recomenda-se rotacionar chaves a cada 90 dias e nunca commitar segredos no repositorio.

## Autenticacao em Dois Fatores (2FA)
O 2FA e obrigatorio para contas com permissao de administrador. Suportamos aplicativos TOTP (Google Authenticator, 1Password, Authy) e codigos de recuperacao de uso unico.
