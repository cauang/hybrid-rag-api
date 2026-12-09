# Deployments e Rollback

## Deploy Continuo via Git
Conecte seu repositorio GitHub na aba **Integracoes**. Cada push na branch `main` dispara um build Docker automaticamente.
O tempo medio de build e de 90 segundos, com zero downtime usando troca blue-green apos passar no endpoint `/health`.

## Variaveis de Ambiente
Configure variaveis por ambiente (`development`, `staging`, `production`) em **Projeto > Variaveis**.
Alteracoes em variaveis de ambiente exigem um novo deploy para entrarem em vigor nos containers em execucao.

## Rollback Rapido
Caso uma versao apresente erro em producao, acesse **Deployments**, selecione a revisao estavel anterior e clique em **Promover para Producao**. O rollback reutiliza a imagem ja construida e leva menos de 15 segundos.
