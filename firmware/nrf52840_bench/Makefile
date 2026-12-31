# SleepEnergyMO v2.4 — Nordic nRF52840 PPK2 Bench Harness Makefile
CC       := arm-none-eabi-gcc
SIZE     := arm-none-eabi-size
EXPORT_DIR ?= ../../OUTPUT_DIR/cascade/c_export_2tier_v2

CFLAGS := -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
          -fstack-usage -std=c99 -Wall -Wextra -Werror -I$(EXPORT_DIR)

.PHONY: all compile-obj clean size

all: compile-obj

compile-obj: main_bench.o
	$(SIZE) main_bench.o

main_bench.o: main_bench.c
	$(CC) $(CFLAGS) -c main_bench.c -o main_bench.o

# Full object build against generated 2-tier cascade C99 files
build-all:
	$(CC) $(CFLAGS) -c $(EXPORT_DIR)/tier0_soa_int16.c -o tier0_soa_int16.o
	$(CC) $(CFLAGS) -c $(EXPORT_DIR)/tier2_soa_int16.c -o tier2_soa_int16.o
	$(CC) $(CFLAGS) -c $(EXPORT_DIR)/cascade_2tier_runtime.c -o cascade_2tier_runtime.o
	$(CC) $(CFLAGS) -DBENCH_PROVIDE_MAIN -c main_bench.c -o main_bench.o
	$(SIZE) tier0_soa_int16.o tier2_soa_int16.o cascade_2tier_runtime.o main_bench.o

clean:
	rm -f *.o *.su *.map *.elf
