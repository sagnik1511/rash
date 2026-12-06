OUTPUT ?=
CXX_STANDARD ?= 20
PKG_CONFIG ?= pkg-config
SHELL := /bin/sh

ifneq ($(strip $(filter Windows_NT,$(OS)) $(MSYSTEM)),)
executable_suffix := .exe
endif

export OUTPUT

.DEFAULT_GOAL := compile
.PHONY: compile FORCE

# Prevent implicit-rule search for the makefile itself.
Makefile: ;

shell_quote = '$(subst ','"'"',$(1))'

define compile_source
	@set -eu; \
	source=$(call shell_quote,$(1)); \
	if [ ! -f "$$source" ]; then \
		printf 'Source file not found: %s\n' "$$source" >&2; exit 2; \
	fi; \
	case "$$source" in /*) ;; *) source="$$PWD/$$source";; esac; \
	output="$$OUTPUT"; \
	if [ -z "$$output" ]; then \
		name=$${source##*/}; output="build/bin/$${name%.*}"; \
	fi; \
	case "$$output" in *.[eE][xX][eE]) ;; *) output="$$output$(executable_suffix)";; esac; \
	if ! command -v "$(PKG_CONFIG)" >/dev/null 2>&1; then \
		printf 'Install pkg-config to locate OpenBLAS.\n' >&2; exit 1; \
	fi; \
	if ! "$(PKG_CONFIG)" --exists openblas && command -v brew >/dev/null 2>&1; then \
		if prefix=$$(brew --prefix openblas 2>/dev/null); then \
			export PKG_CONFIG_PATH="$$prefix/lib/pkgconfig$${PKG_CONFIG_PATH:+:$$PKG_CONFIG_PATH}"; \
		fi; \
	fi; \
	if ! "$(PKG_CONFIG)" --exists openblas; then \
		printf 'OpenBLAS development files not found. Install OpenBLAS or set PKG_CONFIG_PATH.\n' >&2; exit 1; \
	fi; \
	include_dir=$$("$(PKG_CONFIG)" --variable=includedir openblas); \
	library_dir=$$("$(PKG_CONFIG)" --variable=libdir openblas); \
	if [ -z "$$include_dir" ] || [ -z "$$library_dir" ]; then \
		printf 'OpenBLAS metadata is missing its include or library directory.\n' >&2; exit 1; \
	fi; \
	mkdir -p -- "$$(dirname -- "$$output")"; \
	$(CXX) -std=c++$(CXX_STANDARD) -O2 $(CPPFLAGS) $(CXXFLAGS) \
		-I"$(CURDIR)" -I"$$include_dir" "$$source" \
		$(LDFLAGS) -L"$$library_dir" -lopenblas $(LDLIBS) -o "$$output"; \
	printf 'Built %s\n' "$$output"
endef

compile:
	$(call compile_source,tests/aSimpleANNNetwork.cpp)

%.cpp: FORCE
	$(call compile_source,$@)

FORCE:
