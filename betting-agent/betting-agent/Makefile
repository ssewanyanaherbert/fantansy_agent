.PHONY: upload env up down test evals backtest ingest grade logs gpu-deepseek gpu-deepseek-2x gpu-glm gpu-minimax ask fantasy

env:            ## create .env from the template
	cp -n .env.example .env || true

up: env         ## core stack (mock LLM, no GPU)
	docker compose up -d --build

down:
	docker compose down

test:           ## unit tests, locally
	pytest -q tests

evals:          ## harness gates, locally
	python -m harness.run_evals

backtest:       ## walk-forward backtest on real CSVs in data/history
	BACKTEST_CSV_GLOB="data/history/*.csv" python -m harness.backtest

ingest:
	docker compose --profile jobs run --rm ingest

grade:
	docker compose run --rm api python -m app.jobs.grade_predictions

logs:
	docker compose logs -f api

gpu-deepseek:
	docker compose --profile deepseek up -d

gpu-deepseek-2x:
	docker compose --profile deepseek-2x up -d

gpu-glm:
	docker compose --profile glm up -d

gpu-minimax:
	docker compose --profile minimax up -d

ask:            ## make ask Q="Arsenal vs Chelsea over 2.5?"
	curl -s localhost:8080/chat -H 'content-type: application/json' -d '{"message": "$(Q)"}' | python -m json.tool

fantasy:        ## make fantasy GW=8
	curl -s localhost:8080/fantasy -H 'content-type: application/json' -d '{"gameweek": $(GW), "budget": 100}' | python -m json.tool

upload:         ## make upload F=slip.png Q="is this good value?"
	curl -s localhost:8080/chat/upload -F message="$(Q)" -F files=@$(F) | python -m json.tool
