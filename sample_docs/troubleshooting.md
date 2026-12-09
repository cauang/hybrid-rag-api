# Resolucao de Problemas (Troubleshooting)

## Erro 401 Unauthorized
Verifique se o token JWT nao expirou (validade de 60 minutos) e se o cabecalho `Authorization` contem o prefixo `Bearer `. Se estiver usando chave de API, confirme se ela possui o escopo necessario para a rota.

## Erro 429 Too Many Requests
Cada chave de API tem limite padrao de 120 requisicoes por minuto no plano Starter e 600 por minuto no plano Pro.
Quando receber 429, respeite o cabecalho `Retry-After` e implemente backoff exponencial no cliente.

## Container falhando no Health Check
A plataforma aguarda resposta HTTP 200 em `GET /health` em ate 30 segundos na porta configurada pela variavel `PORT` (padrao `8000`).
Confirme nos logs do deploy se a aplicacao esta escutando em `0.0.0.0` e nao apenas em `127.0.0.1`.
