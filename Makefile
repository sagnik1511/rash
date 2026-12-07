OUTPUT ?=
CXX_STANDARD ?= 20
PKG_CONFIG ?= pkg-config
SHELL := /bin/sh

ifneq ($(strip $(filter Windows_NT,$(OS)) $(MSYSTEM)),)
executable_suffix := .exe
build_platform := Windows
else
build_platform := $(shell uname -s)
endif

SMALL ?= $(if $(filter Darwin Linux Windows,$(build_platform)),1,0)
optimization_flags := -O2
ifeq ($(SMALL),1)
ifneq ($(executable_suffix),)
optimization_flags += -ffunction-sections -fdata-sections
small_link_flags := -Wl,--gc-sections,--strip-all
else ifeq ($(build_platform),Darwin)
small_link_flags := -Wl,-dead_strip,-dead_strip_dylibs,-x
else ifeq ($(build_platform),Linux)
optimization_flags += -ffunction-sections -fdata-sections
small_link_flags := -Wl,--gc-sections,--strip-all,--as-needed
else
$(error SMALL=1 supports macOS, Linux, and Windows UCRT64)
endif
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
	case "$$source" in \
		"$$PWD"/tests/*|"$$PWD"/./tests/*) \
			if ! grep -Eq '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]([.][.]/)*rash/[^>"]+[.](h|hpp)[>"]' "$$source"; then \
				printf 'Test source %s must directly include a RASH header\n' "$$source" >&2; exit 2; \
			fi ;; \
	esac; \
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
	set --; \
	stb_dir="$${source%/*}/vendor/stb"; \
	if [ -f "$$stb_dir/stb_image.h" ]; then \
		set -- -isystem "$$stb_dir"; \
	fi; \
	mkdir -p -- "$$(dirname -- "$$output")"; \
	$(CXX) -std=c++$(CXX_STANDARD) $(optimization_flags) $(CPPFLAGS) $(CXXFLAGS) \
		-I"$(CURDIR)" -I"$$include_dir" "$$@" "$$source" \
		$(LDFLAGS) $(small_link_flags) -L"$$library_dir" -lopenblas $(LDLIBS) -o "$$output"; \
	printf 'Built %s\n' "$$output"
endef

# With positional sources, let their individual targets handle compilation.
ifeq ($(filter %.cpp,$(MAKECMDGOALS)),)
compile:
	$(call compile_source,tests/aSimpleANNNetwork.cpp)
endif

%.cpp: FORCE
	$(call compile_source,$@)

FORCE:
