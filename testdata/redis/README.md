# Isolated Redis integration environment

This Redis Stack instance is disposable and must not point at production data.

```bash
docker compose -f testdata/redis/docker-compose.yml up -d
docker exec aillm-redis-pass redis-cli CONFIG SET requirepass only-secret
```

PowerShell:

```powershell
$env:AILLM_REDIS_INTEGRATION="1"
$env:REDIS_TEST_ADDR="127.0.0.1:16379"
$env:REDIS_TEST_PASSWORD_ADDR="127.0.0.1:16380"
$env:REDIS_TEST_PASSWORD="only-secret"
go test -count=1 ./controller -run "RedisIntegration"
```

Race detection with Redis integration:

```bash
docker run --rm --add-host=host.docker.internal:host-gateway \
  -v "$PWD:/src" -v "$(go env GOMODCACHE):/go/pkg/mod" -w /src \
  -e CGO_ENABLED=1 -e GOTOOLCHAIN=local \
  -e AILLM_REDIS_INTEGRATION=1 \
  -e REDIS_TEST_ADDR=host.docker.internal:16379 \
  -e REDIS_TEST_PASSWORD_ADDR=host.docker.internal:16380 \
  -e REDIS_TEST_PASSWORD=only-secret \
  golang:1.26.12 go test -race -count=1 ./...
```

Stop and remove the containers after the suite:

```bash
docker compose -f testdata/redis/docker-compose.yml down -v
```

The tests create unique key prefixes and delete only the keys and indexes they created. Redis integration tests skip unless `AILLM_REDIS_INTEGRATION=1` is set.
