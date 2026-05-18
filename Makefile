PYTHONPATH := src

.PHONY: prepare baseline transformer submission-baseline submission-transformer submission-ensemble

prepare:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.prepare_data --config configs/default.yaml

baseline:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.train_baseline --config configs/default.yaml

transformer:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.train_transformer --config configs/default.yaml

submission-baseline:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model baseline

submission-transformer:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model transformer

submission-ensemble:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model ensemble
