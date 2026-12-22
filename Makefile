PACKAGE         := pypolar

PYLINT_TARGETS  := $(PACKAGE)/*.py tests/*.py docs/*.py docs/images/*.py .github/scripts/*.py
RST_TARGETS     := README.rst CHANGELOG.rst docs/index.rst docs/changelog.rst docs/jones-or-mueller.rst
WHEEL_TEST_DEPS := pytest pyserial
EXTRA_RCHECKS   := physverify firmware-test
# unit tests only (no physverify checks), so local runs match the CI badge
COVERAGE_OPTS   := -p no:physverify
# needs an ellipsometer
LITE_SKIP_NOTEBOOKS := 10d-Ellipsometry.ipynb
REALCLEAN_PATHS := docs/omlc.org docs/refractiveindex.info

include common.mk

## firmware-test  - Compile the Arduino sketch on this computer and simulate the ellipsometer
.PHONY: firmware-test
firmware-test:
	@mkdir -p build
	$(CXX) -std=c++17 -Wall -Wextra -Werror -Ifirmware/simulation \
	  firmware/simulation/simulate.cpp -o build/simulate-digitalread
	build/simulate-digitalread
	$(CXX) -std=c++17 -Wall -Wextra -Werror -Ifirmware/simulation -DUSE_DIRECT_PORT_READ=1 -D__AVR_ATmega328P__ \
	  firmware/simulation/simulate.cpp -o build/simulate-portread
	build/simulate-portread
	@echo "✅ Firmware simulation complete"

## physverify     - Physics verification (local only) + static scan
.PHONY: physverify
physverify:
	$(RUN) physverify scan $(PACKAGE)
	$(RUN) physverify run tests/verify_physics.py

## readme         - Remake images in readme
.PHONY: readme
readme:
	$(RUN) python "docs/images/make_readme_images.py"
