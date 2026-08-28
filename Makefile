# Live tests need LLM_API_KEY. Put it in .env (gitignored, see .env.example)
# and run `make test-live` — everything else goes through npm scripts.

# Seam for verification: `make test-live NPM=...` swaps the runner.
NPM ?= npm

.PHONY: test-live
test-live:
	@set -a; [ -f .env ] && . ./.env; set +a; \
	if [ -z "$$LLM_API_KEY" ]; then \
		echo "LLM_API_KEY is not set — create .env from .env.example"; exit 1; \
	fi; \
	LLMKIT_LIVE=1 $(NPM) test
