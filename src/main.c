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

    // On récupère les arguments optionnels
    if (argc >= 3)
        epoque = atoi(argv[2]);

    if (argc >= 4)
        lr = atof(argv[3]);

    if (argc >= 5)
        train_ratio = atof(argv[4]);

    if (argc >= 6)
        normalisation = atoi(argv[5]);

    


    dataset *data = charger_dataset(fichier);

    printf("n = %d\n", data->n);
    printf("dim = %d\n", data->dim);

    perceptron *perce = creer_perceptron(data->dim, lr);


    printf("Accuracy avant : %.2f%%\n", accuracy(perce, data) * 100);

    
    apprentissage(epoque, perce, data);


    printf("Accuracy apres : %.2f%%\n", accuracy(perce, data) * 100);


    for (int i = 0; i < perce->dim_entree; i++)
    {
        printf("Poids %d : %f\n", i, perce->poids[i]);
    }


    printf("Biais : %f\n", perce->biais);

    // etape 9:

        matrice_confusion m = calculer_confusion(perce, data, 1);

        printf("\nMatrice de confusion :\n");
        printf("TP : %d\n", m.TP);
        printf("FP : %d\n", m.FP);
        printf("TN : %d\n", m.TN);
        printf("FN : %d\n", m.FN);

        printf("Accuracy : %.2f%%\n", calculer_accuracy(m) * 100);
        printf("Precision : %.2f%%\n", precision(m) * 100);
        printf("Rappel : %.2f%%\n", rappel(m) * 100);
        printf("F1-score : %.2f%%\n", f1_score(m) * 100);

  
    liberer_perceptron(perce);
    liberer_dataset(data);

    return 0;
}