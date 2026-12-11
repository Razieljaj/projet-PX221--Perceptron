#ifndef DATASET_H
#define DATASET_H // Ceci évite que le compilateur rencontre plusieurs fois la définition de struct Dataset

typedef struct Dataset
{
    int n;
    int dim;
    double **x;
    int *labels;
} dataset;

/* Crée un dataset initialisé à zéro. L'appelant libère le résultat. */
dataset *creer_dataset(int n, int dim);

/* Libère le dataset et toute la mémoire qu'il contient. */
void liberer_dataset(dataset *data);


dataset *charger_dataset(const char *fichier);


void shuffle_dataset(dataset *data);

void separer_dataset(dataset *data, double proportion, dataset **train_data, dataset **test_data);

#endif