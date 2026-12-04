
#include <stdio.h>
#include <stdlib.h>
#include "../include/dataset.h"
#include "../include/perceptron.h"

int main(void)
{
    // Charger le dataset depuis le fichier CSV
    dataset *my_dataset = charger_dataset("data/champignons200.csv");

    if (my_dataset == NULL)
    {
        fprintf(stderr, "Erreur de chargement du dataset\n");
        return 1;
    }

    // Afficher les dimensions du dataset
    printf("n = %d, dim = %d\n", my_dataset->n, my_dataset->dim);



    // Afficher les caracteristiques et les labels
    for (int i = 0; i < my_dataset->n; i++)
    {

        for (int j = 0; j < my_dataset->dim; j++)
        {
            printf("%g ", my_dataset->x[i][j]);
        }

        printf("label = %d\n", my_dataset->labels[i]);
    }

    perceptron *my_perceptron = creer_perceptron(my_dataset->dim, 0.1);

    if (my_perceptron == NULL)
    {
        fprintf(stderr, "Erreur de creation du perceptron\n");
        liberer_dataset(my_dataset);
        return 1;
    }

    double y = perceptron_predict(my_perceptron, my_dataset->x[0]);

    printf("Prediction = %f\n", y);


    // Test de la fonction shuffle_dataset
    dataset *train_data = NULL;
    dataset *test_data = NULL;// On créé deux pointeurs vers les structures dont on aura besoin
    separer_dataset(my_dataset, 0.8, &train_data, &test_data);
    printf("Train : %d\nTest : %d\n",train_data->n, test_data->n);
    liberer_dataset(train_data);
    liberer_dataset(test_data);


    // Liberer toute la memoire apres la derniere utilisation
    liberer_perceptron(my_perceptron);
    liberer_dataset(my_dataset);

    return 0;
}
