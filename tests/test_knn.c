#include "knn.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

struct Point {
    double x;
    int label;
};

static double pointDistance(const void *a, const void *b) {
    double dx = ((const struct Point *)a)->x - ((const struct Point *)b)->x;
    return dx * dx;
}

static int pointClass(const void *item) {
    return ((const struct Point *)item)->label;
}

static void testList(void) {
    struct Point a = {1, 0};
    struct Point b = {2, 1};
    Collection *list = createList();
    assert(list != NULL);
    assert(appendListItem(list, &a) == 0);
    assert(appendListItem(list, &b) == 0);
    assert(appendListItem(list, NULL) == -1);
    assert(getListItem(list, 1) == &b);
    assert(getListItem(list, 2) == NULL);
    assert(removeListItem(list, 1) == &b);
    assert(list->head == list->tail);
    assert(removeListItem(list, 0) == &a);
    assert(list->size == 0 && list->head == NULL && list->tail == NULL);
    assert(appendListItem(list, &b) == 0);
    assert(getListItem(list, 0) == &b);
    freeList(list, NULL);
}

static void testKnn(void) {
    struct Point points[] = {{9, 7}, {0, 0}, {11, 7}, {1, 0}, {10, 7}};
    const struct Point query = {0.5, 0};
    Collection *train = createList();
    assert(train != NULL);
    for (size_t i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
        assert(appendListItem(train, &points[i]) == 0);
    }
    assert(predictKnn(train, &query, 1, pointDistance, pointClass) == 0);
    assert(predictKnn(train, &query, 4, pointDistance, pointClass) == 0);
    assert(predictKnn(train, &query, 5, pointDistance, pointClass) == 7);
    assert(predictKnn(train, &query, 9, pointDistance, pointClass) == 7);
    assert(predictKnn(train, &query, 0, pointDistance, pointClass) == -1);
    freeList(train, NULL);
}

static void testSplit(void) {
    struct Point points[8];
    Collection *data = createList();
    assert(data != NULL);
    for (size_t i = 0; i < sizeof(points) / sizeof(points[0]); i++) {
        points[i] = (struct Point){(double)i, i < 4};
        assert(appendListItem(data, &points[i]) == 0);
    }

    Collection *train = NULL;
    Collection *test = NULL;
    Collection *trainAgain = NULL;
    Collection *testAgain = NULL;
    assert(splitCollection(data, 0.75, 42, pointClass, &train, &test) == 0);
    assert(splitCollection(data, 0.75, 42, pointClass, &trainAgain, &testAgain) == 0);
    assert(train->size == 6 && test->size == 2);
    int trainPositive = 0;
    for (size_t i = 0; i < train->size; i++) {
        void *item = getListItem(train, i);
        assert(item == getListItem(trainAgain, i));
        trainPositive += pointClass(item);
        for (size_t j = 0; j < test->size; j++) {
            assert(item != getListItem(test, j));
        }
    }
    assert(trainPositive == 3);
    for (size_t i = 0; i < test->size; i++) {
        assert(getListItem(test, i) == getListItem(testAgain, i));
    }
    freeList(testAgain, NULL);
    freeList(trainAgain, NULL);
    freeList(test, NULL);
    freeList(train, NULL);
    freeList(data, NULL);
}

static void testMetrics(void) {
    int actual[] = {1, 1, 1, 0, 0, 0};
    int predicted[] = {1, 1, 0, 1, 1, 0};
    struct Metrics metrics = computeMetrics(actual, predicted, 6);
    assert(fabs(metrics.accuracy - 0.5) < 1e-12);
    assert(fabs(metrics.precision - 0.5) < 1e-12);
    assert(fabs(metrics.recall - 2.0 / 3.0) < 1e-12);
    assert(fabs(metrics.f1 - 4.0 / 7.0) < 1e-12);

    double values[] = {1, 2, 3};
    double mean, std;
    assert(computeMeanStd(values, 3, &mean, &std) == 0);
    assert(mean == 2.0 && std == 1.0);
}

static void testPreprocessing(void) {
    Collection *data = loadPokemon("tests/fixtures/pokemon.csv");
    assert(data != NULL && data->size == 4);
    Collection *train = createList();
    Collection *test = createList();
    assert(train != NULL && test != NULL);
    void *first = getListItem(data, 0);
    void *second = getListItem(data, 1);
    void *third = getListItem(data, 2);
    assert(pokemonClass(first) == 0 && pokemonClass(second) == 1);
    assert(appendListItem(train, first) == 0);
    assert(appendListItem(train, second) == 0);
    assert(appendListItem(test, third) == 0);
    assert(appendListItem(test, getListItem(data, 3)) == 0);

    /* Training values 1 and 3 give mean 2 and scale 1. */
    assert(preparePokemon(train, test) == 0);
    assert(fabs(pokemonDistance(second, third) - 64.0) < 1e-12);
    /* Refit with the original test rows as training data. */
    assert(preparePokemon(test, train) == 0);
    assert(fabs(pokemonDistance(second, third) - 2.56) < 1e-12);

    freeList(test, NULL);
    freeList(train, NULL);
    freeList(data, freePokemon);
}

int main(void) {
    testList();
    testKnn();
    testSplit();
    testMetrics();
    testPreprocessing();
    puts("PASS: list, kNN, stratified split, metrics, and CSV preprocessing");
    return 0;
}
