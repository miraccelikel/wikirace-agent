// Tasks offered on the opening screen: selection tasks between widely known pages, picked by hand from those whose
// start and target both have many incoming links. A few of them are drawn at random on every visit.
import type { Group, Task } from './data/types';

export const STARTER_POOL: Record<Group, number[]> = {
  '2': [52, 108, 208, 420, 480, 596, 604, 808, 828, 932, 1180, 1332, 1548, 1584, 1644, 1648, 1788, 1820, 1852, 2032, 2224, 2332, 2504,
    2508, 2592, 2696, 2760, 2908, 2912, 2968, 2972, 2984, 3028, 3032],
  '3': [345, 357, 505, 561, 597, 605, 757, 769, 833, 905, 1233, 1265, 1425, 1513, 1605, 1881, 1889, 2085, 2213, 2405, 2425, 2473, 2593,
    2969, 3029, 3053],
  '4': [26, 282, 370, 462, 598, 630, 690, 758, 802, 810, 1298, 1454, 1522, 1770, 2054, 2334, 2426, 2510, 2814, 2970, 3054],
  '5+': [359, 371, 935, 1571, 2047, 2619],
};

/** How many tasks of each distance are shown together. */
export const STARTER_MIX: [Group, number][] = [['2', 3], ['3', 2], ['4', 2], ['5+', 1]];

export function drawStarters(tasks: Task[], random: () => number = Math.random): Task[] {
  return STARTER_MIX.flatMap(([group, count]) => {
    const left = [...STARTER_POOL[group]];
    return Array.from({ length: count }, () => tasks[left.splice(Math.floor(random() * left.length), 1)[0]]);
  });
}
