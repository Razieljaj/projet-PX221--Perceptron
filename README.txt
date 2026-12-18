voici tous les paramètres (et leur explication) à indiquer pour l'éxecution du fichier.
les données présentes ici correspondent aux paramètres de "base" donnés au perceptron.
Exemple de commande utilisée :  ./perceptron fichier [epochs] [lr] [train_ratio] [normalisation]
								./perceptron data/champignons200.csv 1000 0.1 0.8 1

fichier
	dataset.csv
	Fichier contenant le jeu de données (les champignons)

epochs
    1000
	Nombre de fois que le perceptron parcourt les données pendant l'apprentissage.

lr
    0.1
	Learning rate (taux d'apprentissage).

train_ratio
	0.8
	Proportion des données utilisée pour l'entraînement.

normalisation
	1
	Active ou désactive la normalisation des données (si elle est implémentée).