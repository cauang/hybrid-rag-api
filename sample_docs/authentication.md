# Autenticação e Chaves de API

## Tokens Bearer e JWT
Todas as requisições para a API da NimbusCloud exigem o cabeçalho `Authorization: Bearer <token>`.
Tokens JWT expiram em 60 minutos. Para renovar sem novo login, chame `POST /auth/refresh` usando o refresh token válido por 7 dias.

## Chaves de API para Integrações
Você pode gerar chaves de API de longa duração no painel em **Configurações > Segurança > Chaves de API**.
Cada chave aceita escopos específicos (`read:projects`, `write:deployments`, `admin:billing`). Recomenda-se rotacionar chaves a cada 90 dias e nunca commitar segredos no repositório.

## Autenticação em Dois Fatores (2FA)
O 2FA é obrigatório para contas com permissão de administrador. Suportamos aplicativos TOTP (Google Authenticator, 1Password, Authy) e códigos de recuperação de uso único.
