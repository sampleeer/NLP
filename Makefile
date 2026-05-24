PYTHONPATH := src

.PHONY: prepare baseline transformer annotation-set curated-eval curated-eval-transformer submission-baseline submission-transformer submission-ensemble

prepare:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.prepare_data --config configs/default.yaml

baseline:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.train_baseline --config configs/default.yaml

transformer:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.train_transformer --config configs/default.yaml

annotation-set:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.create_annotation_set --config configs/default.yaml

curated-eval:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.evaluate_curated_subset --config configs/default.yaml

curated-eval-transformer:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.evaluate_curated_subset --config configs/default.yaml --include-transformer

submission-baseline:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model baseline

submission-transformer:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model transformer

submission-ensemble:
	PYTHONPATH=$(PYTHONPATH) python -m disaster_tweets.predict --config configs/default.yaml --model ensemble
