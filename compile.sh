#!/bin/bash
gcc -x c -fPIC -shared -O3 -Wall libc/main.c -o lib.so
