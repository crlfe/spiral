#pragma once

// Group iterations of a loop into pairs or quads to improve optimization.
//
// Body will be called once for each group of elements, at the Group size
// until there are not enough elements at the tail of the iteration.
//
// The tail handling can be omitted by setting Align to a divisor of count.
// For example: if count will always be even, Align can be set to 2 to drop
// the single-element tail. If Align is set incorrectly, trailing elements
// may be skipped.
//
template <int Group = 4, int Align = 1, class Body>
__attribute__((always_inline)) void grouped_loop(int count, Body body) {
  static_assert(Group == 4 || Group == 2 || Group == 1);
  static_assert(Align >= 1 && Align <= Group && Group % Align == 0);

  int g = 0;
  for (; g + Group <= count; g += Group) {
    body.template operator()<Group>(g);
  }
  if constexpr (Group > 2 && Align <= 2) {
    if (g + 2 <= count) {
      body.template operator()<2>(g);
      g += 2;
    }
  }
  if constexpr (Group > 1 && Align == 1) {
    if (g + 1 <= count) {
      body.template operator()<1>(g);
    }
  }
}
