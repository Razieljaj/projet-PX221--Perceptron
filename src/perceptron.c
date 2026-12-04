#include "../include/perceptron.h"
#include <math.h>
#include <stdlib.h>

perceptron *creer_perceptron(int dim, double taux_apprentissage)
{
    if (dim <= 0)
    {
        return NULL;
    }

    perceptron *perce = calloc(1, sizeof *perce); // La fonction calloc est parfaite, elle permet d'allouer de la mémoire pour un tableau de n éléments de taille size
    if (perce == NULL)
    {
        return NULL;
    }

    perce->dim_entree = dim;
    perce->taux_apprentissage = taux_apprentissage;
    perce->poids = calloc((size_t)dim, sizeof *perce->poids);

    if (perce->poids == NULL)
    {
        liberer_perceptron(perce);
        return NULL;
    }

    return perce;
}

void liberer_perceptron(perceptron *perce)
{
    if (perce == NULL)
    {
        return;
    }

    free(perce->poids);
    free(perce);
}

double sigmoid(double z)
{
    return 1.0 / (1.0 + exp(-z));
}

// partie 3 :
double perceptron_predict(const perceptron *perce, const double *x)
{
    double z = perce->biais;

    for (int i = 0; i < perce->dim_entree; i++)
    {
        z = z + perce->poids[i] * x[i];
    }

    return sigmoid(z);
}

double accuracy(perceptron *perce, dataset *data)
{
    int correct = 0;

    for (int i = 0; i < data->n; i++)
    {
        double y = perceptron_predict(perce, data->x[i]);
        int prediction = y >= 0.5 ? 1 : 0;
        if (prediction == data->labels[i])
        {
            correct++;
        }
    }

    return (double)correct / data->n;
}

void apprentissage(int epoque, perceptron *perce, dataset *data)
{
    for (int i = 0; i < epoque; i++)
    {
        shuffle_dataset(data);
        for (int j = 0; j < data->n; j++)
        {
            mise_a_jour_des_poids_et_du_biais(perce, data->x[j], &data->labels[j]);
        }
    }
}

void mise_a_jour_des_poids_et_du_biais(perceptron *perce, double *x, int *label)
{
    double y = perceptron_predict(perce, x);
    double erreur = *label - y;
    double lr = perce->taux_apprentissage;
    double *w_i = perce->poids;
    double *b = &perce->biais;
    
    for (int i = 0; i < perce->dim_entree; i++) {
       w_i[i] = w_i[i] + lr * erreur * x[i];
    }

    *b = *b + lr * erreur;
}