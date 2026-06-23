PROTO_DIR = ../../shared/proto
PYTHON_OUT = ../../shared/proto/generated/python
GO_OUT = ../../shared/proto/generated/go

.PHONY: python go all clean

python:
	mkdir -p $(PYTHON_OUT)
	python -m grpc_tools.protoc \
		-I$(PROTO_DIR) \
		--python_out=$(PYTHON_OUT) \
		--grpc_python_out=$(PYTHON_OUT) \
		$(PROTO_DIR)/common.proto \
		$(PROTO_DIR)/retrieval.proto
	# Create __init__.py for generated packages
	touch $(PYTHON_OUT)/__init__.py

go:
	mkdir -p $(GO_OUT)
	protoc \
		-I$(PROTO_DIR) \
		--go_out=$(GO_OUT) --go_opt=paths=source_relative \
		--go-grpc_out=$(GO_OUT) --go-grpc_opt=paths=source_relative \
		$(PROTO_DIR)/common.proto \
		$(PROTO_DIR)/retrieval.proto

all: python go

clean:
	rm -rf $(PYTHON_OUT) $(GO_OUT)
