#include "knn.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

struct List *createList(void) {
    struct List *list = malloc(sizeof(*list));
    if (list == NULL) {
        return NULL;
    }
    list->head = NULL;
    list->tail = NULL;
    list->size = 0;
    return list;
}

static struct ListNode *createNode(void *item) {
    struct ListNode *node = malloc(sizeof(*node));
    if (node == NULL) {
        return NULL;
    }
    node->item = item;
    node->next = NULL;
    return node;
}

int appendListItem(struct List *list, void *item) {
    if (list == NULL || item == NULL || list->size == SIZE_MAX) {
        return -1;
    }

    struct ListNode *node = createNode(item);
    if (node == NULL) {
        return -1;
    }

    if (list->tail == NULL) {
        list->head = node;
        list->tail = node;
    } else {
        list->tail->next = node;
        list->tail = node;
    }

    list->size++;
    return 0;
}

void *getListItem(const struct List *list, size_t index) {
    if (list == NULL || index >= list->size) {
        return NULL;
    }

    const struct ListNode *current = list->head;
    for (size_t i = 0; i < index; i++) {
        current = current->next;
    }
    return current->item;
}

void *removeListItem(struct List *list, size_t index) {
    if (list == NULL || index >= list->size) {
        return NULL;
    }

    struct ListNode *previous = NULL;
    struct ListNode *removed = list->head;

    for (size_t i = 0; i < index; i++) {
        previous = removed;
        removed = removed->next;
    }

    void *item = removed->item;
    if (previous == NULL) {
        list->head = removed->next;
    } else {
        previous->next = removed->next;
    }

    if (removed == list->tail) {
        list->tail = previous;
    }

    list->size--;
    free(removed);
    return item;
}

void freeList(struct List *list, FreeFn freeItem) {
    if (list == NULL) {
        return;
    }

    struct ListNode *current = list->head;
    while (current != NULL) {
        struct ListNode *next = current->next;
        if (freeItem != NULL) {
            freeItem(current->item);
        }
        free(current);
        current = next;
    }
    free(list);
}

// k-nearest neighbors

struct Neighbor {
    double distance;
    int classLabel;
};

int predictKnn(const Collection *train, const void *query, size_t k,
               DistanceFn distance, ClassFn getClass) {
    if (train == NULL || query == NULL || k == 0 ||
        distance == NULL || getClass == NULL || train->size == 0) {
        return -1;
    }

    if (k > train->size) {
        k = train->size;
    }
    if (k > SIZE_MAX / sizeof(struct Neighbor)) {
        return -1;
    }

    struct Neighbor *neighbors = malloc(k * sizeof(*neighbors));
    if (neighbors == NULL) {
        return -1;
    }

    size_t used = 0;
    const struct ListNode *current = train->head;
    while (current != NULL) {
        double dist = distance(query, current->item);
        int classLabel = getClass(current->item);
        if (!isfinite(dist) || dist < 0.0 || classLabel < 0) {
            free(neighbors);
            return -1;
        }

        size_t position;
        if (used < k) {
            position = used;
            used++;
        } else {
            if (dist >= neighbors[k - 1].distance) {
                current = current->next;
                continue;
            }
            position = k - 1;
        }

        while (position > 0 && neighbors[position - 1].distance > dist) {
            neighbors[position] = neighbors[position - 1];
            position--;
        }

        neighbors[position].distance = dist;
        neighbors[position].classLabel = classLabel;
        current = current->next;
    }

    /* Tied votes go to the class with the closest neighbor.
       Equal distances preserve the order of the training list. */
    int bestClass = -1;
    size_t bestVotes = 0;
    for (size_t i = 0; i < used; i++) {
        size_t votes = 0;
        for (size_t j = 0; j < used; j++) {
            if (neighbors[i].classLabel == neighbors[j].classLabel) {
                votes++;
            }
        }
        if (votes > bestVotes) {
            bestVotes = votes;
            bestClass = neighbors[i].classLabel;
        }
    }

    free(neighbors);
    return bestClass;
}

// Stratified splitting

struct ClassGroup {
    int label;
    size_t count;
    size_t quota;
    size_t assigned;
};

static unsigned long long nextRandom(unsigned long long *state) {
    unsigned long long value = (*state += 0x9E3779B97F4A7C15ULL);
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

int splitCollection(const Collection *data, double trainShare,
                    unsigned long long seed, ClassFn getClass,
                    Collection **train, Collection **test) {
    if (data == NULL || getClass == NULL || train == NULL || test == NULL ||
        train == test || !isfinite(trainShare) ||
        trainShare <= 0.0 || trainShare >= 1.0) {
        return -1;
    }

    size_t n = data->size;
    if (n > SIZE_MAX / sizeof(void *) ||
        n > SIZE_MAX / sizeof(struct ClassGroup)) {
        return -1;
    }

    void **items = NULL;
    struct ClassGroup *groups = NULL;
    Collection *newTrain = NULL;
    Collection *newTest = NULL;

    if (n != 0) {
        items = malloc(n * sizeof(*items));
        groups = calloc(n, sizeof(*groups));
        if (items == NULL || groups == NULL) {
            goto error;
        }
    }

    const struct ListNode *current = data->head;
    for (size_t i = 0; i < n; i++) {
        items[i] = current->item;
        current = current->next;
    }

    /* Shuffle a copy of the pointers using Fisher–Yates. */
    unsigned long long state = seed;
    for (size_t i = n; i > 1; i--) {
        size_t j = nextRandom(&state) % i;
        void *temp = items[i - 1];
        items[i - 1] = items[j];
        items[j] = temp;
    }

    size_t groupCount = 0;
    for (size_t i = 0; i < n; i++) {
        int label = getClass(items[i]);
        if (label < 0) {
            goto error;
        }
        size_t j = 0;
        while (j < groupCount && groups[j].label != label) {
            j++;
        }
        if (j == groupCount) {
            groups[j].label = label;
            groupCount++;
        }
        groups[j].count++;
    }

    for (size_t i = 0; i < groupCount; i++) {
        groups[i].quota = (size_t)round((double)groups[i].count * trainShare);
    }

    newTrain = createList();
    newTest = createList();
    if (newTrain == NULL || newTest == NULL) {
        goto error;
    }

    for (size_t i = 0; i < n; i++) {
        int label = getClass(items[i]);
        size_t j = 0;
        while (j < groupCount && groups[j].label != label) {
            j++;
        }

        if (j == groupCount) {
            goto error;
        }
        if (groups[j].assigned < groups[j].quota) {
            if (appendListItem(newTrain, items[i]) != 0) {
                goto error;
            }
            groups[j].assigned++;
        } else if (appendListItem(newTest, items[i]) != 0) {
            goto error;
        }
    }

    free(items);
    free(groups);
    *train = newTrain;
    *test = newTest;
    return 0;

error:
    freeList(newTrain, NULL);
    freeList(newTest, NULL);
    free(items);
    free(groups);
    return -1;
}

// Metrics and summary statistics

struct Metrics computeMetrics(const int *actual, const int *predicted, size_t count) {
    struct Metrics result;
    if (actual == NULL || predicted == NULL || count == 0) {
        result.accuracy = NAN;
        result.precision = NAN;
        result.recall = NAN;
        result.f1 = NAN;
        return result;
    }

    size_t tp = 0, tn = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < count; i++) {
        int isPositive = actual[i] == 1;
        int predictedPositive = predicted[i] == 1;
        if (isPositive && predictedPositive) {
            tp++;
        } else if (!isPositive && !predictedPositive) {
            tn++;
        } else if (!isPositive) {
            fp++;
        } else {
            fn++;
        }
    }

    result.accuracy = ((double)tp + (double)tn) / (double)count;
    result.precision = tp + fp ? (double)tp / (double)(tp + fp) : 0.0;
    result.recall = tp + fn ? (double)tp / (double)(tp + fn) : 0.0;
    double total = result.precision + result.recall;
    result.f1 = total > 0.0 ?
        2.0 * result.precision * result.recall / total : 0.0;
    return result;
}

int computeMeanStd(const double *values, size_t count, double *mean, double *std) {
    if (values == NULL || mean == NULL || std == NULL || count == 0) {
        return -1;
    }

    double sum = 0.0;
    for (size_t i = 0; i < count; i++) {
        sum += values[i];
    }
    double average = sum / (double)count;

    double varianceSum = 0.0;
    for (size_t i = 0; i < count; i++) {
        double difference = values[i] - average;
        varianceSum += difference * difference;
    }
    double deviation = count > 1 ? sqrt(varianceSum / (double)(count - 1)) : 0.0;

    *mean = average;
    *std = deviation;
    return 0;
}
