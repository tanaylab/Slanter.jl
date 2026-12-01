include deps/common.mk

# Slanter's tests don't use NestedTests, so a second runner would only repeat them.
export TEST_RUNNERS ?= 1
