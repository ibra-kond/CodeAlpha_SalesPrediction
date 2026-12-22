# Guide : comprendre et défendre le projet

Pour un développeur qui débute en data science. Tous les chiffres viennent de `reports/metrics.json`.

## 1. Le raisonnement en une page

**La question.** Comment répartir un budget entre TV, radio et presse ? Il faut d'abord prévoir les
ventes pour un budget donné, puis chercher la meilleure répartition.

**Le résultat.** Sur 40 marchés jamais vus, l'erreur moyenne est de 0,526 millier d'unités, contre
4,747 si l'on répond toujours la médiane, et 2,088 avec une règle basée sur le budget total.

**Ce qui fait la différence.** Deux idées tirées des graphiques : la TV et la radio se renforcent
(interaction), et la TV rapporte de moins en moins (rendements décroissants).

**La limite principale.** Le modèle décrit ce qui va ensemble, pas ce qui cause quoi.

## 2. Les idées propres à la data science

### Pourquoi pas une série temporelle
Le sujet parle de ventes « futures », mais le fichier n'a pas de date. Chaque ligne est un marché
différent. On compare des marchés entre eux : c'est une régression **transversale**. Utiliser le
numéro de ligne comme date inventerait un ordre qui n'existe pas.

### Validation croisée et jeu de test
On découpe l'entraînement en 5 parts, on apprend sur 4, on mesure sur la 5e, 25 fois au total. On
obtient une moyenne et un écart-type, donc le bruit de la mesure. Les 40 marchés de test servent
une seule fois, à la fin, pour annoncer un score honnête.

### Fuite de données
C'est quand le modèle voit, à l'entraînement, une information qu'il n'aura pas en production. Ici,
tout ce qui s'apprend est dans un `Pipeline` réappris à chaque découpage, la séparation précède
l'exploration, et la fourchette est calibrée sans le test.

### Incertitude, deux niveaux à ne pas confondre
- **La fourchette de prévision** (± 0,629) répond à « où tomberont les ventes de ce marché ? ». Elle vient de la
  méthode conforme : on mesure les erreurs sur des marchés que le modèle n'a pas vus, et on garde
  la largeur qui en couvre 80 %.
- **L'intervalle du gain** répond à « la différence entre deux répartitions est-elle solide ? ». On
  réentraîne le modèle 200 fois sur des marchés retirés au sort, et on regarde la dispersion.

### Association et causalité
Si les grands marchés reçoivent plus de publicité *et* achètent plus, le modèle verra un lien même
si la publicité ne fait rien. Seule une expérience, où le hasard décide qui reçoit le nouveau
budget, permet de conclure. C'est le rôle du test A/B géographique.

## 3. Ce que disent les résultats

| Modèle | MAE en validation croisée |
|---|---|
| `dummy_median` | 4,161 ± 0,573 |
| `total_budget_rule` | 1,954 ± 0,329 |
| `linear` | 1,254 ± 0,157 |
| `sqrt` | 1,242 ± 0,149 |
| `log` | 1,636 ± 0,214 |
| `linear_interaction` | 0,684 ± 0,117 |
| `sqrt_interaction` | 0,637 ± 0,098 |
| `log_interaction` | 1,290 ± 0,181 |
| `ridge_quadratic` | 0,453 ± 0,084 |
| `random_forest` | 0,640 ± 0,149 |
| `gradient_boosting` | 0,559 ± 0,098 |

- **L'interaction** fait passer l'erreur de 1,254 à 0,684. C'est le gain le plus important.
- **Le log** fait moins bien que la droite (1,636) : sa courbure est trop forte.
- **La Ridge quadratique** (0,453) bat le meilleur modèle plus simple de plus d'un écart-type. Elle est retenue.
- **Forêt et boosting** font moins bien : avec 160 lignes, une formule lisse généralise mieux.
- **La fourchette est trop étroite** : 70,0 % de couverture au lieu de 80 %. Le critère (70 à 90 %) est atteint
  de justesse. Dites-le vous-même avant qu'on vous le demande.

## 4. Glossaire

| Terme | Sens |
|---|---|
| MAE | Écart moyen, en valeur absolue, entre prévision et réalité |
| RMSE | Comme la MAE, mais les grosses erreurs pèsent plus |
| R² | Part des variations des ventes expliquée ; 1 est parfait, 0 vaut la moyenne |
| Interaction | L'effet d'un canal dépend du niveau d'un autre |
| Rendements décroissants | Chaque dollar de plus rapporte moins que le précédent |
| Ridge | Régression linéaire qui limite la taille des coefficients |
| Résidu | Réalité moins prévision |
| VIF | Mesure la redondance entre variables ; inquiétant au-delà de 5 à 10 |
| Intervalle de confiance | Valeurs plausibles d'un coefficient |
| HC3 | Intervalle valable même si les erreurs n'ont pas toutes la même dispersion |
| Bootstrap | Retirer au sort dans l'échantillon pour mesurer une incertitude |
| Couverture | Part des vraies valeurs qui tombent dans la fourchette |
| PSI | Indice d'écart entre les données récentes et celles d'entraînement |

## 5. Quinze questions probables

1. **Pourquoi ne pas avoir fait de série temporelle ?**
   Il n'y a pas de date. Chaque ligne est un marché, pas un mois. Inventer une date aurait donné un
   résultat faux.

2. **Pourquoi la MAE ?**
   Elle se lit dans l'unité des ventes et chaque erreur compte en proportion de sa taille. Je publie aussi la
   RMSE (0,643) et le R² (0,987).

3. **Pourquoi ce modèle plutôt que la régression linéaire simple ?**
   La droite se trompe de façon régulière aux deux extrémités de la TV. La Ridge quadratique passe de
   1,254 à 0,453 en validation croisée, bien au-delà d'un écart-type.

4. **Pourquoi pas du deep learning ou un gros boosting ?**
   Avec 160 lignes, le boosting fait déjà moins bien (0,559). Plus de complexité n'apporterait que
   du surapprentissage.

5. **Comment savez-vous que la TV et la radio se renforcent ?**
   Le coefficient du produit TV × Radio vaut 0,00105, avec un intervalle de 0,00087 à 0,00123 qui exclut zéro. Le
   graphique le montre aussi.

6. **La presse est-elle inutile ?**
   On ne peut pas le dire. Son coefficient (0,0028) a un intervalle de -0,0136 à 0,0191, qui contient zéro :
   aucun effet détectable *dans ces données*. Ce n'est pas une preuve d'absence d'effet.

7. **Pourtant la presse est corrélée aux ventes ?**
   Oui, mais elle est aussi corrélée à la radio. Une fois la radio prise en compte, le lien disparaît.

8. **Avez-vous vérifié la colinéarité ?**
   Oui. Le VIF des trois budgets ne dépasse pas 1,18. Celui du terme d'interaction est plus élevé
   (6,7), par construction, sans gêner la prévision.

9. **Les résidus sont-ils normaux ?**
   Non, le test de Jarque-Bera le rejette, à cause de quelques marchés presque sans TV. C'est pourquoi
   j'utilise des intervalles HC3 et une fourchette conforme, qui ne supposent pas cette normalité.

10. **Votre fourchette à 80 % couvre 70 %. Est-ce un échec ?**
    Elle est trop étroite, et je l'affiche. J'avais accepté 70 à 90 % : c'est la limite basse. Avec 40 marchés,
    le hasard peut expliquer une partie de l'écart. La couverture est plus faible pour les petits
    budgets (64,3 %).

11. **Comment fonctionne l'optimiseur ?**
    Une grille sur deux canaux, le troisième reçoit le reste, puis des zooms successifs. Il fonctionne avec tout
    type de modèle, respecte exactement le total, et ne sort pas des budgets observés.

12. **Le gain affiché (+5,20) est-il garanti ?**
    Non. L'intervalle (3,96 à 6,09) mesure l'incertitude du modèle, pas la causalité. Et un optimiseur
    choisit le point le plus flatteur : le gain réel est en général plus petit.

13. **Comment valider une recommandation ?**
    Par un test A/B géographique : des zones comparables, la moitié tirée au sort reçoit la nouvelle
    répartition, les autres ne changent rien, puis on compare les ventes sur plusieurs semaines.

14. **Pourquoi le CSV n'est-il pas dans le dépôt ?**
    Kaggle indique une licence inconnue. Sans autorisation claire, je ne le redistribue pas. Le README explique
    comment l'obtenir, et l'empreinte SHA-256 permet de vérifier le fichier.

15. **Peut-on l'utiliser demain dans une entreprise ?**
    Non. Il faut des données locales et récentes, un volume suffisant, un réentraînement, une validation sur
    le marché visé, un test A/B, puis un pilote. Le logiciel est prêt pour cela, pas le modèle.
