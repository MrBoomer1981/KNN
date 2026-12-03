#ifndef KNN_H
#define KNN_H

#include <stddef.h>

typedef void (*FreeFn)(void *item);
typedef double (*DistanceFn)(const void *a, const void *b);
typedef int (*ClassFn)(const void *item);

struct ListNode {
    void *item;
    struct ListNode *next;
};

typedef struct List {
    struct ListNode *head;
    struct ListNode *tail;
    size_t size;
} Collection;

Collection *createList(void);
int appendListItem(Collection *list, void *item);
void *getListItem(const Collection *list, size_t index);
void *removeListItem(Collection *list, size_t index);

/* Pass NULL to release the nodes only, or a callback to release each item. */
void freeList(Collection *list, FreeFn freeItem);

/* Returns a nonnegative class label, or -1 on invalid input or allocation failure. */
int predictKnn(const Collection *train, const void *query, size_t k,
               DistanceFn distance, ClassFn getClass);

/* On success, both outputs contain borrowed pointers to the original items. */
int splitCollection(const Collection *data, double trainShare, unsigned long long seed,
                    ClassFn getClass, Collection **train, Collection **test);

struct Metrics {
    double accuracy;
    double precision;
    double recall;
    double f1;
};

/* Binary classification metrics with 1 as the positive class. */
struct Metrics computeMetrics(const int *actual, const int *predicted, size_t count);
int computeMeanStd(const double *values, size_t count, double *mean, double *std);

/* Each loader owns its records. Each prepare function fits a transform on train. */
Collection *loadPokemon(const char *path);
int preparePokemon(const Collection *train, const Collection *test);
double pokemonDistance(const void *a, const void *b);
int pokemonClass(const void *item);
void freePokemon(void *item);

Collection *loadSpeedDating(const char *path);
int prepareSpeedDating(const Collection *train, const Collection *test);
double speedDatingDistance(const void *a, const void *b);
int speedDatingClass(const void *item);
void freeSpeedDating(void *item);

Collection *loadStudents(const char *path);
int prepareStudents(const Collection *train, const Collection *test);
double studentDistance(const void *a, const void *b);
int studentClass(const void *item);
void freeStudent(void *item);

#endif
