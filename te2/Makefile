.PHONY: all exam solution check-code clean

TEXSMITH := uv run texsmith
ROOT_DIR := $(abspath ../../..)
EXAM_DIR := $(CURDIR)
EXAM_DIR_REL := $(patsubst $(ROOT_DIR)/%,%,$(EXAM_DIR))
BUILD_DIR := $(ROOT_DIR)/build/$(EXAM_DIR_REL)
CONFIG := $(EXAM_DIR)/config.yml
SOURCES := $(wildcard $(EXAM_DIR)/*.md)
TEMPLATE := exam
ASSET_DIR := $(EXAM_DIR)/assets
CPP_SOURCES := $(wildcard $(ASSET_DIR)/*.cpp)
CPP_FLAGS := -std=c++20 -Wall -Wextra -pedantic

all: check-code exam solution

check-code:
ifneq ($(strip $(CPP_SOURCES)),)
	g++ $(CPP_FLAGS) -c $(CPP_SOURCES)
endif

exam: check-code
	mkdir -p $(BUILD_DIR)/exam
	$(TEXSMITH) -o$(BUILD_DIR)/exam -t$(TEMPLATE) $(CONFIG) $(SOURCES) --build
	mv $(BUILD_DIR)/exam/main.pdf $(BUILD_DIR)/exam/exam.pdf

solution: check-code
	mkdir -p $(BUILD_DIR)/solution
	$(TEXSMITH) -o$(BUILD_DIR)/solution -t$(TEMPLATE) $(CONFIG) $(SOURCES) --build -a solution=true
	mv $(BUILD_DIR)/solution/main.pdf $(BUILD_DIR)/solution/solution.pdf

clean:
	rm -rf $(BUILD_DIR)
