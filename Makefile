CC ?= cc
CFLAGS ?= -O2
WARNINGS = -std=c11 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude
SOURCES = src/knn.c src/datasets.c
HEADER = include/knn.h

.PHONY: all test sanitize data benchmark clean

all: build/knn-bench

build:
	mkdir -p $@

build/knn-bench: src/benchmark.c $(SOURCES) $(HEADER) | build
	$(CC) $(CPPFLAGS) $(INCLUDES) $(CFLAGS) $(WARNINGS) $(LDFLAGS) -o $@ src/benchmark.c $(SOURCES) $(LDLIBS) -lm

build/test-knn: tests/test_knn.c $(SOURCES) $(HEADER) | build
	$(CC) $(CPPFLAGS) $(INCLUDES) $(CFLAGS) $(WARNINGS) -UNDEBUG $(LDFLAGS) -o $@ tests/test_knn.c $(SOURCES) $(LDLIBS) -lm

build/test-knn-sanitize: tests/test_knn.c $(SOURCES) $(HEADER) | build
	$(CC) $(CPPFLAGS) $(INCLUDES) $(WARNINGS) -UNDEBUG -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer $(LDFLAGS) -o $@ tests/test_knn.c $(SOURCES) $(LDLIBS) -lm

test: build/test-knn
	./build/test-knn

sanitize: build/test-knn-sanitize
	./build/test-knn-sanitize

data:
	sh scripts/fetch-data.sh

benchmark: build/knn-bench
	./build/knn-bench

clean:
	rm -rf build
