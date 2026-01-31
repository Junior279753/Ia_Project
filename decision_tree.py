import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


#La base de données "Diabetes" est disponible sur Kaggle. Cette base de données contient 
# des informations sur des patientes féminines âgées d'au moins 21 ans et provenant de 
# populations amérindiennes Pima, qui ont été examinées pour déterminer s'ils avaient un 
# diabète de type 2. Les caractéristiques incluent des mesures telles que la taille, 
# le poids, l'âge, le nombre de grossesses, la pression artérielle, etc.
#https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database


diabete = pd.read_csv("diabetes.csv")
# print(diabete.head())

# print(diabete.info())

# print(diabete.describe())

X = diabete.drop("Outcome", axis = 1)
# print(X)

y = diabete["Outcome"]
# print(y)

# print(diabete.isnull().sum())

# here i'm spliting the dataset
X_train, X_test , y_train , y_test = train_test_split(X,y,test_size = 0.2, random_state = 42)

# creation and fiting of the decision tree model
tree = DecisionTreeClassifier(random_state = 42)
tree.fit(X_train,y_train)

# plt.figure(figsize = (20,10))
# plot_tree(tree, feature_names = X.columns)
# plt.show()



# # Génération des boxplots bivariés pour chaque variable numérique sur des graphiques séparés
# for col in ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']:
#     sns.boxplot(data=diabete, x='Outcome', y=col)
#     plt.title(f'Boxplot de la variable "{col}" par rapport à la variable cible "Outcome"')
#     plt.xlabel('Diabétique (1) ou non diabétique (0)')
#     plt.ylabel(col)
#     plt.show()

# show the importances
# importances =  tree.feature_importances_
# indices = np.argsort(importances)[::-1]
# plt.figure(figsize = (10,8))
# plt.title("The importances of every attribute")

# plt.bar(range(X_train.shape[1]),importances[indices])
# plt.xticks(range(X_train.shape[1]),X.columns[indices], rotation = 90)
# plt.tight_layout()
# plt.show()



# # prediction on the train set
# y_train_pred = tree.predict(X_train)

# # Évaluation des performances sur l'ensemble d'entraînement
# train_accuracy = accuracy_score(y_train, y_train_pred)

# print('Performance sur la base apprentissage')
# print('Train Accuracy : ', train_accuracy)

# # # Prédictions sur l'ensemble de test
# y_test_pred = tree.predict(X_test)

# # # Évaluation des performances sur l'ensemble de test
# print('Performance sur la base test')
# test_accuracy = accuracy_score(y_test, y_test_pred)

# print('Test Accuracy : ', test_accuracy)



# Optimisation de l'arbre de décision par validation croisé

# Liste des profondeurs maximales à tester
max_depths = range(1, 15)

# Liste pour stocker les scores de validation croisée
cv_scores = []

# Pour chaque profondeur maximale, entraîner un arbre de décision et calculer le score de validation croisée
for depth in max_depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(tree, X_train, y_train, cv=10)
    cv_scores.append(np.mean(scores))

# Tracer le graphique de validation croisée pour choisir la complexité de l'arbre optimal
plt.plot(max_depths, cv_scores)
plt.xlabel("Profondeur maximale de l'arbre")
plt.ylabel("Score de validation croisée")
plt.title("Validation croisée pour l'arbre de décision")
plt.show()

# Trouver la profondeur maximale qui donne le meilleur score de validation croisée
best_depth = max_depths[np.argmax(cv_scores)]
print('La meilleure profondeur maximale est :', best_depth)

# Construire l'arbre de décision avec la profondeur maximale choisie
tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
tree.fit(X_train, y_train)

plt.figure(figsize=(10,5))
plot_tree(tree, feature_names=X.columns)
plt.show()


# prediction on the train set
y_train_pred = tree.predict(X_train)

# Évaluation des performances sur l'ensemble d'entraînement
train_accuracy = accuracy_score(y_train, y_train_pred)

print("Performance sur la base apprentissage après optimisation de l'arbre de décision")
print("Train Accuracy : ", train_accuracy)

# # Prédictions sur l"ensemble de test
y_test_pred = tree.predict(X_test)

# # Évaluation des performances sur l'ensemble de test
print("Performance sur la base test après optimisation de l'arbre de décision")
test_accuracy = accuracy_score(y_test, y_test_pred)

print("Test Accuracy : ", test_accuracy)