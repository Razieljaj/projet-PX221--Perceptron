perceptron: main.o perceptron.o dataset.o
	gcc main.o perceptron.o dataset.o -o perceptron -lm

main.o: src/main.c
	gcc -c src/main.c -o main.o -Wall -Wextra -Werror -g -O0

dataset.o: src/dataset.c 
	gcc -c src/dataset.c -o dataset.o -Wall -Wextra -Werror -g -O0

perceptron.o: src/perceptron.c
	gcc -c src/perceptron.c -o perceptron.o -Wall -Wextra -Werror -g -O0

clean: 
	rm *.o perceptron
	