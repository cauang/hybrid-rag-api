# Deployments e Rollback

## Deploy Contínuo via Git
Conecte seu repositório GitHub na aba **Integrações**. Cada push na branch `main` dispara um build Docker automaticamente.
O tempo médio de build é de 90 segundos, com zero downtime usando troca blue-green após passar no endpoint `/health`.

## Variáveis de Ambiente
Configure variáveis por ambiente (`development`, `staging`, `production`) em **Projeto > Variáveis**.
Alterações em variáveis de ambiente exigem um novo deploy para entrarem em vigor nos containers em execução.

## Rollback Rápido
Caso uma versão apresente erro em produção, acesse **Deployments**, selecione a revisão estável anterior e clique em **Promover para Produção**. O rollback reutiliza a imagem já construída e leva menos de 15 segundos.
