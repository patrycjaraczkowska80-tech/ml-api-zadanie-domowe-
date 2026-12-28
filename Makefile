DOCKER_USER ?= twoj_login
IMAGE = $(DOCKER_USER)/ml-api:latest
export DOCKER_USER
.PHONY: test build push deploy all stop
test:
	/Users/PatrycjaR/jupyter-env/bin/python -m pytest test_api.py -v
build:
	docker build -t $(IMAGE) .
push:
	docker push $(IMAGE)
deploy:
	docker compose up -d --pull always
all:
	$(MAKE) test
	$(MAKE) build
	$(MAKE) push
	$(MAKE) deploy
stop:
	docker compose down
