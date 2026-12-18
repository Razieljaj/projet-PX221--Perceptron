#include "../include/dataset.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

dataset *creer_dataset(int n, int dim)
{
    if (n <= 0 || dim <= 0)
    {
        return NULL;
    }

    dataset *data = calloc(1, sizeof *data); // La fonction calloc est parfaite, elle permet d'allouer de la mémoire pour un tableau de n éléments de taille size
    if (data == NULL)
    {
        return NULL;
    }

    data->n = n;
    data->dim = dim;
    data->x = calloc((size_t)n, sizeof *data->x);
    data->labels = calloc((size_t)n, sizeof *data->labels);

    if (data->x == NULL || data->labels == NULL)
    {
        liberer_dataset(data);
        return NULL;
    }

    for (int i = 0; i < n; i++)
    {
        data->x[i] = calloc((size_t)dim, sizeof *data->x[i]);
        if (data->x[i] == NULL)
        {
            liberer_dataset(data);
            return NULL;
        }
    }

    return data;
}

void liberer_dataset(dataset *data)
{
    if (data == NULL)
    {
        return;
    }

    if (data->x != NULL)
    {
        for (int i = 0; i < data->n; i++)
        {
            free(data->x[i]);
        }
    }

    free(data->x);
    free(data->labels);
    free(data);
}

/*telecharger le fichier */

dataset *charger_dataset(const char *fichier)
{
    // 1. Ouvrir le fichier
    FILE *f = fopen(fichier, "r");
    if (f == NULL)
        return NULL;

    char ligne[256];
    int n = 0, dim = 0;

    // 2. Trouver dim avec la premiere ligne
    if (fgets(ligne, sizeof ligne, f) == NULL)
    {
        fclose(f);
        return NULL;
    }

    for (int j = 0; ligne[j] != '\0'; j++)
    {
        if (ligne[j] == ',')
            dim++;
    }

    // Revenir au debut pour compter toutes les lignes
    rewind(f);

    // 3. Trouver n
    while (fgets(ligne, sizeof ligne, f) != NULL)
    {
        if (ligne[0] == '\n' || ligne[0] == '\r')
            continue;

        n++;
    }

    if (ferror(f) || n == 0 || dim == 0)
    {
        fclose(f);
        return NULL;
    }

    // 4. Revenir au debut et creer le dataset
    rewind(f);

    dataset *data = creer_dataset(n, dim);

    if (data == NULL)
    {
        fclose(f);
        return NULL;
    }

    // 5. Remplir les tableaux
    int i = 0, erreur = 0;

    while (fgets(ligne, sizeof ligne, f) != NULL)
    {
        if (ligne[0] == '\n' || ligne[0] == '\r')
            continue;

        if (i >= n)
        {
            erreur = 1;
            break;
        }

        char *p = ligne;
        char *fin;

        // Remplir les caracteristiques
        for (int j = 0; j < dim; j++)
        {
            double valeur = strtod(p, &fin);

            if (fin == p || *fin != ',')
            {
                erreur = 1;
                break;
            }

            data->x[i][j] = valeur;
            p = fin + 1;
        }

        if (erreur)
            break;

        // Remplir le label
        long label = strtol(p, &fin, 10);

        if (fin == p || (label != 0 && label != 1) ||
            (*fin != '\n' && *fin != '\r' && *fin != '\0'))
        {
            erreur = 1;
            break;
        }

        data->labels[i] = (int)label;
        i++;
    }

    // 6. Fermer le fichier et gerer les erreurs
    if (ferror(f) || i != n)
        erreur = 1;

    if (fclose(f) != 0)
        erreur = 1;

    if (erreur)
    {
        liberer_dataset(data);
        return NULL;
    }

    return data;
}

void shuffle_dataset(dataset *data)
{
    if (data == NULL)
    {
        return;
    }

    for (int i = data->n - 1; i > 0; i--)
    {
        int j = rand() % (i + 1);

        double *temp_x = data->x[i];
        data->x[i] = data->x[j];
        data->x[j] = temp_x;

        int temp_label = data->labels[i];
        data->labels[i] = data->labels[j];
        data->labels[j] = temp_label;
    }
}

void separer_dataset(dataset *data, double proportion, dataset **train_data, dataset **test_data){

    if (data == NULL || train_data == NULL || test_data == NULL || proportion <= 0.0 || proportion >= 1.0){
        return;
    }

    // On initialise 2 entiers aux proportions des datasets que l'on veut créer.
    int n_train = floor(data->n * proportion);
    int n_test = data->n - n_train;
    
    // On créé 2 nouveaux datasets
    *train_data = creer_dataset(n_train, data->dim);
    *test_data = creer_dataset(n_test, data->dim);


    // Initialisation des 2 nouveux datasets avec les valeurs de l'ancien
    for (int i = 0; i < n_train; i++){
        for (int j = 0; j < data->dim; j++){
            (*train_data)->x[i][j] = data->x[i][j]; //parcours de tout le dataset
        }
        (*train_data)->labels[i] = data->labels[i]; //on n'oublie pas de faire de même de pour les labels
    }

    for (int i = 0; i < n_test; i++){
        for (int j = 0; j < data->dim; j++){
            (*test_data)->x[i][j] = data->x[n_train + i][j];
        }
        (*test_data)->labels[i] = data->labels[n_train + i];
    }

}

// etape 8: 

normalisation *calculer_normalisation(dataset *data)
{
    if (data == NULL || data->n <= 0 || data->dim <= 0)
    {
        return NULL;
    }

    normalisation *norm = calloc(1, sizeof *norm);

    if (norm == NULL)
    {
        return NULL;
    }
    norm->dim = data->dim;
    norm->min = calloc(data->dim, sizeof(double));
    norm->max = calloc(data->dim, sizeof(double));

    if (norm->min == NULL || norm->max == NULL)
    {
        liberer_normalisation(norm);
        return NULL;
    }

    for (int j = 0; j < data->dim; j++)
    {
        norm->min[j] = data->x[0][j];
        norm->max[j] = data->x[0][j];

        for (int i = 1; i < data->n; i++)
        {
            if (data->x[i][j] < norm->min[j])
            {
                norm->min[j] = data->x[i][j];
            }
            if (data->x[i][j] > norm->max[j])
            {
                norm->max[j] = data->x[i][j];
            }
        }
    }
    return norm;
}

void appliquer_normalisation(dataset *data, normalisation *norm)
{
    for (int i = 0; i < data->n; i++)
    {
        for (int j = 0; j < data->dim; j++)
        {
            if (norm->max[j] == norm->min[j])
            {
                data->x[i][j] = 0.0;
            }
            else
            {
                data->x[i][j] = (data->x[i][j] - norm->min[j]) / (norm->max[j] - norm->min[j]);
            }
        }
    }
}

void liberer_normalisation(normalisation *norm)
{
    free(norm->min);
    free(norm->max);
    free(norm);
}