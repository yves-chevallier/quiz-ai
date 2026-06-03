# Connaissances générales

Répondre aux questions à choix multiple ci-dessous. À vous de déterminer si plusieurs réponses sont possibles ou non. Pour chaque question, cochez la ou les bonnes réponses. Une proposition incorrecte ou manquante est considérée comme une erreur.

## - { points=1 }

Quel est l'intérêt de `std::unique_lock` par rapport à `std::lock_guard` ?

- [ ] Il acquiert plusieurs mutex simultanément en évitant l'interblocage.
- [ ] Il remplace le mutex par une variable atomique.
- [x] Il permet le déverrouillage temporaire du mutex avant la fin de la portée de l'objet.
- [ ] Il permet de n'avoir qu'un seul propriétaire du mutex à la fois.
- [ ] Il est plus rapide que `std::lock_guard` pour les sections critiques très courtes.
- [ ] Il est conçu pour être utilisé avec des sémaphores plutôt que des mutex.

## - { points=1 }

Un algorithme dit *embarrassingly parallel* est :

- [ ] Un algorithme qui est inefficace en parallèle et qui doit être exécuté séquentiellement.
- [ ] Un algorithme qui nécessite une synchronisation intensive entre les threads pour éviter les conditions de course.
- [ ] Un algorithme qui est conçu pour être exécuté sur un seul thread et qui ne peut pas être parallélisé.
- [x] Un algorithme qui peut être facilement parallélisé sans nécessiter de communication ou de synchronisation entre les threads.
- [ ] Un algorithme qui est particulièrement difficile à paralléliser en raison de sa complexité ou de ses dépendances.

## - { points=1 }

Une condition de course est une situation où :

- [ ] Un thread attend indéfiniment pour acquérir un mutex.
- [ ] Un thread est bloqué en attente d'une condition qui ne se produit jamais.
- [x] Le comportement du programme dépend de l'ordonnancement des threads.
- [ ] Un thread est interrompu de manière inattendue par une exception.

## - { points=1 }

Le terme *famine* (*starvation*) en programmation concurrente désigne :

- [x] Un thread qui ne parvient pas à accéder à une ressource partagée.
- [ ] Un thread qui ne peut pas générer d'appels systèmes.
- [ ] Un thread qui est interrompu de manière inattendue par une exception.
- [ ] Un thread qui est en attente d'une condition qui ne se produit jamais.

## - { points=1 }

Quel est le rôle de la méthode `notify_all` dans le contexte des variables conditionnelles ?

- [ ] Permets de mieux gérer les exceptions.
- [ ] Permets d'interrompre tous les threads.
- [ ] Déclenche une exception dans tous les threads.
- [ ] Envoie un signal système via un tube.
- [x] Permets de réveiller tous les threads en attente sur cet objet.

## - { points=1 }

Un processus zombie est un processus qui :

- [ ] Est en cours d'exécution mais ne répond pas aux signaux.
- [ ] Est en attente d'une ressource partagée.
- [x] A terminé son exécution mais dont le parent n'a pas encore récupéré le code de retour.
- [ ] Est bloqué en attente d'une condition qui ne se produit jamais.
- [ ] Est infecté par le Ophiocordyceps.

## - { points=1 }

La bibliothèque OpenMP (*Open Multi-Processing*) est une API souvent utilisée en C, C++ et Fortran. Quelles sont les affirmations correctes concernant OpenMP ?

- [ ] Elle permet de gérer les exceptions
- [x] Elle permet de paralléliser des boucles et des sections de code.
- [ ] Elle optimise la répartition sur les cœurs du processeur lors de l'utilisation de `std::thread`.
- [ ] Elle permet la réception de signaux système au sein des threads.
- [x] Sa syntaxe est basée sur des pragma.

## - { points=1 }

Qu'est-ce qui est vrai concernant la mémoire cache dans les systèmes multiprocesseurs ?

- [x] Chaque cœur de processeur possède généralement sa propre mémoire cache de niveau 1 (L1).
- [ ] L1 est partagée entre tous les cœurs de processeur.
- [x] L3 est plus grande que L1 mais plus lente.
- [ ] L2 est directement interfacée avec la mémoire principale (RAM).
- [x] Le faux-partage (*false sharing*) peut survenir lorsque des données utilisées par différents threads partagent la même ligne de cache.
- [ ] La mémoire cache est non volatile, ce qui signifie qu'elle conserve les données même lorsque le système est éteint.

## - { points=1 }

Dans le contexte de la programmation concurrente, qu'est-ce qu'un `future` ?

- [ ] Une nouvelle version d'un programme.
- [ ] Une variable partagée entre plusieurs threads.
- [x] Un moyen de récupérer le résultat d'une tâche asynchrone.
- [ ] Un outil de débogage
- [ ] Un type de mutex
- [x] La résultante d'une promesse.
- [ ] Ce que Emmet Lathrop Brown ramène à Marty McFly en 1985.

## - { points=1 }

Quelle est la meilleure définition de `std::barrier` en C++20 ?

- [ ] Un type de mutex qui permet à un seul thread d'accéder à une ressource partagée à la fois.
- [ ] Un outil de débogage pour détecter les conditions de course dans les programmes multithread.
- [ ] Un mécanisme de communication entre processus qui permet de partager des données entre processus indépendants.
- [x] Un mécanisme de synchronisation qui permet à un groupe de threads d'attendre jusqu'à ce que tous les threads aient atteint un point de rendez-vous avant de continuer.

## - { points=1 }

Sous Linux, quel appel système est utilisé en priorité pour traiter les exclusions mutuelles ?

- [ ] `sem_wait`
- [ ] `shm_open`
- [ ] `pthread_spin_lock`
- [x] `futex`
- [ ] `fork`
- [ ] `mutex`
- [ ] `fcntl`
- [ ] `clone`

## - { points=1 }

Quels avantages `std::jthread` apporte-t-il par rapport à `std::thread` ?

- [x] Il rejoint automatiquement le thread lors de sa destruction (RAII).
- [ ] Il est compatible avec Java, d'où son nom.
- [x] Il prend en charge l'annulation coopérative via `std::stop_token`.
- [ ] Il garantit l'exécution sur un cœur dédié.
- [ ] Il interrompt brutalement le thread au moment de sa destruction.

## - { points=1 }

Quels sont les principaux problèmes de performances liés aux programmes multithreadés travaillant sur des données partagées ?

- [x] Le faux-partage (*false sharing*)
- [ ] Une mauvaise prédiction de branchement (prédicteur de branchement)
- [x] La loi d'Amdahl qui stipule que le gain de performance d'un programme parallèle est limité par la partie séquentielle du code.
- [x] La présence de nombreuses sections critiques protégées par des mutex.
- [ ] L'utilisation excessive de boucles.
- [ ] L'utilisation d'un thread pool basé sur `std::hardware_concurrency` pour gérer les threads.

## - { points=1 }

Quel appel système utilisé pour dupliquer le processus courant, et retournant le PID du processus enfant au parent et 0 au processus enfant ?

- [ ] `exec()`
- [x] `fork()`
- [ ] `clone()`
- [ ] `spawn()`
- [ ] `thread()`
- [ ] `process()`

## - { points=1 }

Que fait un `join` sur un thread en C++ ?

- [ ] Il vérifie si le thread est encore en vie sans le bloquer.
- [ ] Il interrompt le thread de manière asynchrone.
- [ ] Il détache le thread, permettant son exécution indépendante.
- [x] Il attend que le thread se termine.
- [ ] Il redémarre le thread depuis le début de sa fonction.
