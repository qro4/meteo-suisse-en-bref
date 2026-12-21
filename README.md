# La météo suisse en bref

Une page qui résume la météo et le climat suisses à partir des données ouvertes de MétéoSuisse, sur le modèle de [Australian climate drivers](https://samuelmarcus-cell.github.io/aus-climate-drivers/). GitHub Actions la reconstruit quatre fois par jour, après chaque run d'ICON-CH2-EPS, et la publie sur GitHub Pages.

Ce n'est pas un produit officiel de MétéoSuisse. Source des données : MétéoSuisse.

## Ce que montre la page

| Section | Données | Collection STAC |
| --- | --- | --- |
| Les neuf prochains jours | Prévisions locales, horaires sur 9 jours, quantiles 10 % et 90 %, symboles, isotherme 0 °C | `ch.meteoschweiz.ogd-local-forecasting` |
| Météogramme par ville | Prévision locale et les 21 membres d'ICON-CH2-EPS superposés | idem + `ogd-forecasting-icon-ch2` |
| Ensemble ICON | Probabilité de plus de 10 mm par jour (jours 1 à 5), médiane, cumul sur 5 jours (médiane et 90 %), ICON-CH1-EPS à 1 km pour 24 h, dispersion des températures par ville | `ogd-forecasting-icon-ch2`, `ogd-forecasting-icon-ch1` |
| Vérification | Erreur de la température maximale prévue, par échéance, sur 60 jours | archive maison (`cache/fc_archive.csv`) |
| Maintenant | Valeurs sur 10 minutes à toutes les stations automatiques ; tableau des stations clés | `ogd-smn`, `messwerte-aktuell/VQHA80.csv` |
| Sept derniers jours | Écart à la norme 1991–2020 par jour et station, pluie et soleil contre la normale | `ogd-smn` (journalier, historique pour les normales) |
| Radar | Cumuls CombiPrecip sur 24 h et 7 jours, dernière image PRECIP | `ogd-radar-precip` |
| Atmosphère | Radiosondage de Payerne : profil, isotherme 0 °C, inversion, 850/500/300 hPa ; isotherme 0 °C prévue | `ogd-radiosounding` |
| Climat | Écart annuel homogène depuis 1864, mois de l'année en cours, rang de l'année | `ogd-nbcn` |

## Autres modèles et produits

| Section | Source | Accès |
| --- | --- | --- |
| Choix de la prévision, comparaison des modèles | Prévision locale MétéoSuisse, ICON-CH2-EPS, IFS et AIFS Single (ECMWF), AROME France 0,025° (Météo-France), C-LAEF 1 km (GeoSphere Austria, famille ALADIN) | ouvert, sans clé (`ecmwf-opendata`, `meteofetch`, API Data Hub GeoSphere) |
| Cartes Europe (pression et jet, 500 hPa et T850, précipitations, T 2 m) | IFS et AIFS, toutes les 6 h jusqu'à 144 h | fichiers PNG dans `_site/maps/` |
| Nowcasting 0–6 h | images PRECIP de MétéoSuisse extrapolées par flux optique (OpenCV) | `pipeline/nowcast.py` |
| Brouillard et stratus | ICON-CH2-EPS, part des membres avec ≥ 85 % de nuages bas (CLCL), par région ; sommet mesuré (radiosondage) et estimé (IFS, 1000–700 hPa) | `pipeline/fog.py`, `ecmwf_maps.inversion_series` |
| Humidité du sol | IFS, couche 0–7 cm (les stations de sol de MétéoSuisse ne sont pas encore ouvertes) | `ecmwf_maps.soil` |
| Profil vertical à Payerne | IFS, 12 niveaux de pression de +0 à +48 h, en attendant les radiosondages en données ouvertes (annoncés pour fin janvier 2027) | `ecmwf_maps.profile_payerne` |
| Prévisions saisonnières | ECMWF SEAS5 (données ouvertes, flux `mmsa`), anomalies mensuelles de température et de précipitations par région sur six mois ; à défaut, la même source via l'API saisonnière d'Open-Meteo | `pipeline/seasonal.py` |
| Potentiel solaire | installation de référence de 1 kWc (plein sud, 30°) : rayonnement d'IFS, AIFS, AROME et C-LAEF, modèle photovoltaïque simple ; production actuelle à partir du rayonnement global mesuré aux stations | `pipeline/solar.py` |
| Climat | séries homogènes NBCN, écarts à la norme préindustrielle 1880–1940 | `observations.climate` |
| Webcams | liens vers des sites publics (SWITCH, Jungfraubahnen, Roundshot, Windfinder, Valais/Wallis Promotion…) | liens seulement |

Non inclus : Google WeatherNext 3 (accès sur demande avec un compte Google Cloud) et Google MetNet (pas de données ouvertes). Le nowcasting INCA de MétéoSuisse n'est disponible que sur demande.

## Langues et textes

La page existe en français, allemand, italien et anglais (boutons en haut à droite, choix mémorisé dans le navigateur). Le texte français sert de clé : `site/i18n_src.py` contient les traductions et produit `site/i18n.json`, que `site/build_site.py` insère dans la page. Après avoir changé un texte de la page : `python site/i18n_tool.py check` liste ce qui manque, puis `python site/i18n_src.py`. Un test vérifie que tout est traduit.

Le résumé « Suisse romande » en tête de page est écrit automatiquement par la page à partir des prévisions locales de MétéoSuisse (Genève, Neuchâtel, Fribourg, Payerne, Sion, Crans-Montana, Leukerbad), du sommet du stratus de l'IFS et de l'indice de brouillard.

## Mon installation solaire (page solaire/)

Une deuxième page, `…/meteo-suisse-en-bref/solaire/`, est consacrée à une installation photovoltaïque précise (par défaut à Domdidier). Elle apprend l'installation à partir de sa production réelle, puis prévoit la production avec chaque modèle météo.

- **Vos données** : déposez les exports de l'onduleur (CSV ou Excel, par 15 minutes, par heure, par jour ou par mois ; Wh, kWh, W ou kW ; compteur cumulé ou valeurs par intervalle) dans `solar/production/`. La consommation de la maison peut être une colonne du même fichier ou des fichiers dans `solar/consumption/`. Chaque dépôt relance la mise à jour.
- **Réglages** : `solar/config.json` (créé au premier passage) : nom, lieu et code de point de prévision, coordonnées, kWc, inclinaison, orientation (0 = sud, −90 = est, +90 = ouest), puissance de l'onduleur, station de rayonnement (PAY), consommation annuelle, batterie, tarifs, seuil d'alerte des pertes.
- **Le modèle** : avec des données horaires, une recherche sur l'inclinaison et l'orientation trouve l'installation physique qui explique le mieux la production avec le rayonnement mesuré à Payerne ; un gradient boosting (scikit-learn) apprend ensuite le reste (ombres, écrêtage, neige, saisons). Les 20 % les plus récents de la période servent de test. Une carte d'ombrage est tirée des heures de ciel clair. Avec des données journalières ou mensuelles, l'orientation de `config.json` est gardée et seul le rendement est appris.
- **La page** : production prévue par source météo, meilleures heures pour consommer, simulation d'autoconsommation et de batterie (réglages gardés dans le navigateur), bilan financier, météo locale de tous les modèles, ce que le modèle a appris, suivi des pertes jour par jour, fiabilité des prévisions passées (archivées dans `cache/solar_fc.csv`).
- **Profils** : en haut de la page, « Nouveau profil » décrit une autre installation (pans de toit en m² ou en kWc, pente, orientation) et une consommation (total annuel ou fichier CSV/Excel lu dans le navigateur). La page calcule ce qu'elle aurait dû produire les 7 derniers jours (rayonnement mesuré à Payerne), ce qu'elle devrait produire les 7 prochains (chaque modèle météo) et une année complète (rayonnement des 12 derniers mois). Les profils restent dans le navigateur, rien n'est envoyé au dépôt.
- **Prix Groupe E** : prix d'achat VARIO par quart d'heure (API publique `api.tariffs.groupe-e.ch/v2/tariffs`, prix intégré), reprise au prix trimestriel de l'OFEN jusqu'à fin 2026 puis au prix du marché suisse (EPEX via Energy-Charts) dès 2027, plus la garantie d'origine. La batterie peut suivre une stratégie « selon les prix » (garder l'énergie pour les heures les plus chères d'ici au prochain surplus), et un tableau dit quoi faire heure par heure. Réglages dans `solar/config.json` : `tariff`, `price_buy`, `price_sell`, `sell_mode`, `go_bonus`, `sell_min`, `eur_chf`.
- Le dépôt est public : les fichiers de production le sont aussi.

## Tableau des neuf jours

Deux onglets : « Modèles » (les villes principales, avec la prévision locale de MétéoSuisse ou un autre modèle) et « Régions » (une trentaine de localités par région, prévision locale MétéoSuisse par code postal). Les dates restent visibles en haut quand on descend, chaque jour montre huit symboles (un par tranche de 3 heures, `jww003i0` pour MétéoSuisse) et toucher une ville ouvre ses courbes juste en dessous. La nébulosité MétéoSuisse (`nprolohs`, `npromths`, `nprohihs`) est convertie en % quelle que soit son unité (fraction, octas ou %), et la couverture totale suit un recouvrement aléatoire des trois couches.

## Fonctionnement

```
pipeline/run_all.py      télécharge et calcule tout        ->  dashboard_data/brief.json
site/build_site.py       insère les données dans la page   ->  _site/index.html
.github/workflows/update.yml   les deux, 4 fois par jour, puis GitHub Pages
```

Chaque étape est indépendante : si une source manque, la page indique la section concernée au lieu d'échouer. Le dossier `cache/` garde les normales journalières des stations (calculées une fois à partir des fichiers historiques) et l'archive des prévisions pour la vérification ; le workflow le recommite avec `[skip ci]`.

## Lancer en local

```bash
pip install -r requirements.txt
python pipeline/run_all.py dashboard_data cache _site
python site/build_site.py dashboard_data _site
open _site/index.html
```

Sans accès réseau, `python pipeline/demo_data.py dashboard_data/brief.json` écrit des données d'exemple au même format ; la page l'indique alors dans un bandeau.

## Mise en ligne

1. Créez un dépôt GitHub et poussez ce dossier.
2. Settings → Pages → Source : **GitHub Actions**.
3. Actions → *Update brief* → *Run workflow*. Le premier run calcule les normales (quelques minutes de plus).

## Méthodes et choix

* Normales journalières 1991–2020 par station, lissées sur 31 jours ; « plaine » = stations sous 1000 m au nord des Alpes, « montagne » = dès 1500 m.
* Climat : moyenne des écarts homogènes (`th9120yv`, `th9120mv`) des stations NBCN retenues, seulement les années où au moins deux tiers d'entre elles ont une valeur. Ce n'est pas la moyenne suisse officielle de MétéoSuisse.
* ICON : la grille triangulaire est ramenée par plus proche voisin sur une grille LV95 de 2 km (1 km pour CH1). Les fenêtres de 24 h partent de l'heure du run. Les panaches prennent la maille la plus proche, sans correction d'altitude.
* Radar : fichiers CPC horaires (`_00060`, heure pleine), en temps réel ; la réanalyse CombiPrecip remplace ces fichiers huit jours plus tard.
* Les noms de colonnes du radiosondage sont retrouvés dans les métadonnées de paramètres de la collection.

Les formats viennent de la documentation (opendatadocs.meteoswiss.ch) et des carnets MeteoSwiss `opendata-nwp-demos` et `opendata-localforecast-demos`. Le code a été écrit sans accès direct à l'API ; le premier run sur GitHub peut révéler un détail de format à corriger : l'état de chaque étape est affiché en bas de la page.

Frontières et lacs : Natural Earth (domaine public). Descriptions des symboles météo : `opendata-localforecast-demos` (BSD 3-Clause, MeteoSwiss) ; les pictogrammes de MétéoSuisse ne sont pas réutilisés, la page dessine les siens.
