#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../include/dataset.h"
#include "../include/perceptron.h"

int main(int argc, char *argv[])
{
    if (argc < 2)
    {
        printf("Erreur : fichier de donnees manquant.\n");
        printf("Usage : %s fichier [epochs] [lr] [train_ratio] [normalisation]\n", argv[0]);
        return 1;
    }

    char *fichier = argv[1];
    int epoque = 1000;
    double lr = 0.1;
    double train_ratio = 1.0;
    int normalisation = 0;

    // Recuperation des arguments optionnels
    if (argc >= 3)
        epoque = atoi(argv[2]);

    if (argc >= 4)
        lr = atof(argv[3]);

    if (argc >= 5)
        train_ratio = atof(argv[4]);

    if (argc >= 6)
        normalisation = atoi(argv[5]);


    dataset *data = charger_dataset(fichier);

    // NOUVEAU : verification du chargement
    if (data == NULL)
    {
        printf("Erreur de chargement du dataset.\n");
        return 1;
    }

    printf("n = %d\n", data->n);
    printf("dim = %d\n", data->dim);


    // ==========================================
    // NOUVEAU : ETAPE 7 - Separation du dataset
    // ==========================================

    srand(time(NULL));
    shuffle_dataset(data);

    dataset *train_data = NULL;
    dataset *test_data = NULL;

    if (train_ratio > 0.0 && train_ratio < 1.0)
    {
        separer_dataset(data, train_ratio, &train_data, &test_data);
    }
    else if (train_ratio == 1.0)
    {
        train_data = data;
    }
    else
    {
        printf("Erreur : train_ratio invalide.\n");
        liberer_dataset(data);
        return 1;
    }

    if (train_data == NULL ||
        (train_ratio < 1.0 && test_data == NULL))
    {
        printf("Erreur de separation du dataset.\n");
        liberer_dataset(train_data);
        liberer_dataset(test_data);
        liberer_dataset(data);
        return 1;
    }

    printf("Nombre d'exemples train : %d\n", train_data->n);

    if (test_data != NULL)
    {
        printf("Nombre d'exemples test : %d\n", test_data->n);
    }


    // ==========================================
    // NOUVEAU : ETAPE 8 - Normalisation
    // ==========================================

    if (normalisation == 1)
    {
        struct Normalisation *norm = calculer_normalisation(train_data);

        if (norm == NULL)
        {
            printf("Erreur de normalisation.\n");

            if (train_data != data)
                liberer_dataset(train_data);

            liberer_dataset(test_data);
            liberer_dataset(data);
            return 1;
        }

        appliquer_normalisation(train_data, norm);

        if (test_data != NULL)
        {
            appliquer_normalisation(test_data, norm);
        }

        liberer_normalisation(norm);
    }


    // ==========================================
    // MODIFIE : Apprentissage sur train_data
    // ==========================================

    perceptron *perce1 = creer_perceptron(train_data->dim, lr);
    perceptron *perce2 = creer_perceptron(train_data->dim, lr);
    perceptron *perce3 = creer_perceptron(train_data->dim, lr);

    perceptron perce = {perce1,perce2,perce3};

    if (perce == NULL)
    {
        printf("Erreur de creation du perceptron.\n");

        if (train_data != data)
            liberer_dataset(train_data);

        liberer_dataset(test_data);
        liberer_dataset(data);
        return 1;
    }

    // NOUVEAU : affichage du biais initial
    printf("Biais avant : %f\n", perce->biais);

    printf("Accuracy avant : %.2f%%\n",
           accuracy(perce, train_data) * 100);

    apprentissage(epoque, perce, train_data);

    printf("Accuracy apres : %.2f%%\n",
           accuracy(perce, train_data) * 100);


    // NOUVEAU : Accuracy sur le dataset de test
    if (test_data != NULL)
    {
        printf("Accuracy test : %.2f%%\n",
               accuracy(perce, test_data) * 100);
    }


    // Affichage des poids et du biais

    for (int i = 0; i < perce->dim_entree; i++)
    {
        printf("Poids %d : %f\n", i, perce->poids[i]);
    }

    printf("Biais apres : %f\n", perce->biais);


    // ==========================================
    // MODIFIE : ETAPE 9 - Matrice de confusion
    // ==========================================

    if (test_data != NULL)
    {
        matrice_confusion m = calculer_confusion(perce, test_data, 1);

        printf("\nMatrice de confusion :\n");
        printf("TP : %d\n", m.TP);
        printf("FP : %d\n", m.FP);
        printf("TN : %d\n", m.TN);
        printf("FN : %d\n", m.FN);

        printf("Accuracy : %.2f%%\n", calculer_accuracy(m) * 100);
        printf("Precision : %.2f%%\n", precision(m) * 100);
        printf("Rappel : %.2f%%\n", rappel(m) * 100);
        printf("F1-score : %.2f%%\n", f1_score(m) * 100);
    }


    // ==========================================
    // MODIFIE : Liberation de la memoire
    // ==========================================

    liberer_perceptron(perce);

    if (train_data != data)
    {
        liberer_dataset(train_data);
    }

    if (test_data != NULL)
    {
        liberer_dataset(test_data);
    }

    liberer_dataset(data);

    return 0;
}