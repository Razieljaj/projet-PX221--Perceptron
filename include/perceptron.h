#ifndef PERCEPTRON_H
#define PERCEPTRON_H // Ceci évite que le compilateur rencontre plusieurs fois la définition de struct Perceptron

#include "dataset.h"

typedef struct Perceptron
{
    double *poids;
    double biais;
    int dim_entree;
    double taux_apprentissage;
} perceptron;

/* Crée un perceptron initialisé à zéro. L'appelant libère le résultat. */
perceptron *creer_perceptron(int dim, double taux_apprentissage);

/* Libère le perceptron et ses poids. */
void liberer_perceptron(perceptron *perce);

/* Calcule la fonction sigmoïde. */
double sigmoid(double z);

/* Retourne la probabilité prédite pour le vecteur d'entrée x. */
double perceptron_predict(const perceptron *perce, const double *x);

/* Calcule la proportion de prédictions correctes sur data. */
double accuracy(perceptron *perce, dataset *data);

/* Entraîne le perceptron pendant le nombre d'époques indiqué. */
void apprentissage(int epoque, perceptron *perce, dataset *data);

/* Met à jour poids et biais pour un exemple étiqueté. */
void mise_a_jour_des_poids_et_du_biais(perceptron *perce, double *x, int *label);

// etape 9:

typedef struct Matrice_confusion
{
    int TP;
    int FP;
    int TN;
    int FN;
} matrice_confusion;

matrice_confusion calculer_confusion(perceptron *perce, dataset *data, int classe_positive);

double calculer_accuracy(matrice_confusion m);

double precision(matrice_confusion m);

double rappel(matrice_confusion m);

double f1_score(matrice_confusion m);

#endif