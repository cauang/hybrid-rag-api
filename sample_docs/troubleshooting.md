# Resolução de Problemas (Troubleshooting)

## Erro 401 Unauthorized
Verifique se o token JWT não expirou (validade de 60 minutos) e se o cabeçalho `Authorization` contém o prefixo `Bearer `. Se estiver usando chave de API, confirme se ela possui o escopo necessário para a rota.

## Erro 429 Too Many Requests
Cada chave de API tem limite padrão de 120 requisições por minuto no plano Starter e 600 por minuto no plano Pro.
Quando receber 429, respeite o cabeçalho `Retry-After` e implemente backoff exponencial no cliente.

## Container falhando no Health Check
A plataforma aguarda resposta HTTP 200 em `GET /health` em até 30 segundos na porta configurada pela variável `PORT` (padrão `8000`).
Confirme nos logs do deploy se a aplicação está escutando em `0.0.0.0` e não apenas em `127.0.0.1`.
