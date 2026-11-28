CC = clang
CFLAGS = -O3 -march=native -shared -fPIC -Wall -Wextra
LIBS = -lm -lpthread

.PHONY: all test clean

all: libengine.so libntuple.so libntuple_res.so libgen5.so

libengine.so: engine.c
	$(CC) $(CFLAGS) -o $@ engine.c $(LIBS)

libntuple.so: ntuple.c engine.c
	$(CC) $(CFLAGS) -o $@ ntuple.c engine.c $(LIBS)

libntuple_res.so: ntuple_res.c engine.c
	$(CC) $(CFLAGS) -o $@ ntuple_res.c engine.c $(LIBS)

libgen5.so: gen5.c ntuple.c engine.c
	$(CC) $(CFLAGS) -o $@ gen5.c ntuple.c engine.c $(LIBS)

test: all
	python3 test_simulator.py

clean:
	rm -f *.so *.o
