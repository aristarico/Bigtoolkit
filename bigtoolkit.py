#!/usr/bin/env python3
"""
bigtoolkit.py

A large single-file Python toolkit. It has three sections:

  1. Text utilities and core data structures
  2. Classic algorithms (sorting, searching, graphs, dynamic programming,
     number theory, string matching, puzzles)
  3. A small law-firm matter and billing manager backed by SQLite, plus the
     unit tests and a command line entry point

Run the self tests:      python bigtoolkit.py test
Run the demo:            python bigtoolkit.py demo
Run the case manager:    python bigtoolkit.py cases --help
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import dataclasses
import datetime
import decimal
import enum
import functools
import heapq
import io
import itertools
import json
import math
import os
import random
import re
import sqlite3
import string
import sys
import textwrap
import time
import unittest
import uuid
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
)

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")


# ===========================================================================
# SECTION 1A: TEXT UTILITIES
# ===========================================================================


def slugify(text: str, sep: str = "-") -> str:
    """Turn arbitrary text into a lowercase URL-safe slug."""
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", sep, text)
    return text.strip(sep)


def title_case(text: str) -> str:
    """Title-case a string but keep small words lowercase (except the first)."""
    small = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "vs"}
    words = text.split()
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        if i > 0 and lw in small:
            out.append(lw)
        else:
            out.append(lw.capitalize())
    return " ".join(out)


def wrap_text(text: str, width: int = 70) -> str:
    """Wrap text to a given width, keeping paragraph breaks."""
    paragraphs = text.split("\n\n")
    return "\n\n".join(textwrap.fill(p, width=width) for p in paragraphs)


def is_palindrome(text: str) -> bool:
    cleaned = [c.lower() for c in text if c.isalnum()]
    return cleaned == cleaned[::-1]


def caesar_cipher(text: str, shift: int) -> str:
    """Shift letters by `shift` places. Negative values decode."""
    result = []
    for ch in text:
        if ch.isalpha():
            base = ord("A") if ch.isupper() else ord("a")
            result.append(chr((ord(ch) - base + shift) % 26 + base))
        else:
            result.append(ch)
    return "".join(result)


def vigenere_cipher(text: str, key: str, decrypt: bool = False) -> str:
    if not key or not key.isalpha():
        raise ValueError("key must be a non-empty alphabetic string")
    key = key.lower()
    out = []
    ki = 0
    for ch in text:
        if ch.isalpha():
            shift = ord(key[ki % len(key)]) - ord("a")
            if decrypt:
                shift = -shift
            base = ord("A") if ch.isupper() else ord("a")
            out.append(chr((ord(ch) - base + shift) % 26 + base))
            ki += 1
        else:
            out.append(ch)
    return "".join(out)


def word_frequencies(text: str, top: Optional[int] = None) -> List[Tuple[str, int]]:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    counts = collections.Counter(words)
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:top] if top else ranked


def levenshtein(a: str, b: str) -> int:
    """Edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("strings must be the same length")
    return sum(x != y for x, y in zip(a, b))


def longest_common_prefix(words: Sequence[str]) -> str:
    if not words:
        return ""
    shortest = min(words, key=len)
    for i, ch in enumerate(shortest):
        for w in words:
            if w[i] != ch:
                return shortest[:i]
    return shortest


def is_anagram(a: str, b: str) -> bool:
    norm = lambda s: sorted(c.lower() for c in s if c.isalnum())
    return norm(a) == norm(b)


def group_anagrams(words: Iterable[str]) -> List[List[str]]:
    groups: Dict[str, List[str]] = collections.defaultdict(list)
    for w in words:
        groups["".join(sorted(w.lower()))].append(w)
    return list(groups.values())


def count_vowels(text: str) -> int:
    return sum(1 for c in text.lower() if c in "aeiou")


def reverse_words(text: str) -> str:
    return " ".join(reversed(text.split()))


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def snake_to_camel(name: str, upper_first: bool = False) -> str:
    parts = name.split("_")
    head = parts[0].capitalize() if upper_first else parts[0].lower()
    return head + "".join(p.capitalize() for p in parts[1:])


def truncate(text: str, limit: int, suffix: str = "...") -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))] + suffix


def run_length_encode(text: str) -> str:
    if not text:
        return ""
    out = []
    count = 1
    for prev, cur in zip(text, text[1:]):
        if cur == prev:
            count += 1
        else:
            out.append(f"{count}{prev}")
            count = 1
    out.append(f"{count}{text[-1]}")
    return "".join(out)


def run_length_decode(encoded: str) -> str:
    return "".join(ch * int(n) for n, ch in re.findall(r"(\d+)(\D)", encoded))


_ROMAN = [
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
    (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
]


def to_roman(n: int) -> str:
    if not 0 < n < 4000:
        raise ValueError("roman numerals support 1..3999")
    out = []
    for value, sym in _ROMAN:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)


def from_roman(s: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(s.upper()):
        v = values[ch]
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]


def number_to_words(n: int) -> str:
    """Spell out an integer in English, for example 1250 -> one thousand two hundred fifty."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        text = f"{_ONES[hundreds]} hundred"
        return text + (f" and {number_to_words(rest)}" if rest else "")
    for scale, name in _SCALES:
        if n >= scale:
            head, rest = divmod(n, scale)
            text = f"{number_to_words(head)} {name}"
            if rest:
                joiner = " and " if rest < 100 else " "
                text += joiner + number_to_words(rest)
            return text
    raise ValueError("number too large")


def mask_string(text: str, visible: int = 4, mask_char: str = "*") -> str:
    if len(text) <= visible:
        return text
    return mask_char * (len(text) - visible) + text[-visible:]


def chunked(seq: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def flatten(nested: Iterable[Any]) -> List[Any]:
    out: List[Any] = []
    for item in nested:
        if isinstance(item, (list, tuple, set)):
            out.extend(flatten(item))
        else:
            out.append(item)
    return out


def dedupe(items: Iterable[T]) -> List[T]:
    seen: Set[Any] = set()
    out: List[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def password_strength(pw: str) -> Tuple[int, List[str]]:
    """Return a score from 0 to 5 and a list of suggestions."""
    score = 0
    tips = []
    if len(pw) >= 12:
        score += 1
    else:
        tips.append("use at least 12 characters")
    if re.search(r"[a-z]", pw):
        score += 1
    else:
        tips.append("add lowercase letters")
    if re.search(r"[A-Z]", pw):
        score += 1
    else:
        tips.append("add uppercase letters")
    if re.search(r"\d", pw):
        score += 1
    else:
        tips.append("add digits")
    if re.search(r"[^\w\s]", pw):
        score += 1
    else:
        tips.append("add a symbol")
    return score, tips


def generate_password(length: int = 16, rng: Optional[random.Random] = None) -> str:
    rng = rng or random.SystemRandom()
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*-_=+"
    while True:
        pw = "".join(rng.choice(alphabet) for _ in range(length))
        if password_strength(pw)[0] == 5:
            return pw


# ===========================================================================
# SECTION 1B: DATA STRUCTURES
# ===========================================================================


class _LNode(Generic[T]):
    __slots__ = ("value", "next")

    def __init__(self, value: T, next: Optional["_LNode[T]"] = None):
        self.value = value
        self.next = next


class LinkedList(Generic[T]):
    """Singly linked list with a tail pointer."""

    def __init__(self, items: Iterable[T] = ()):
        self.head: Optional[_LNode[T]] = None
        self.tail: Optional[_LNode[T]] = None
        self._size = 0
        for item in items:
            self.append(item)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        node = self.head
        while node:
            yield node.value
            node = node.next

    def __repr__(self) -> str:
        return "LinkedList([" + ", ".join(repr(v) for v in self) + "])"

    def __contains__(self, value: object) -> bool:
        return any(v == value for v in self)

    def __getitem__(self, index: int) -> T:
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError("index out of range")
        node = self.head
        for _ in range(index):
            node = node.next  # type: ignore[union-attr]
        return node.value  # type: ignore[union-attr]

    def append(self, value: T) -> None:
        node = _LNode(value)
        if self.tail:
            self.tail.next = node
        else:
            self.head = node
        self.tail = node
        self._size += 1

    def prepend(self, value: T) -> None:
        node = _LNode(value, self.head)
        self.head = node
        if self.tail is None:
            self.tail = node
        self._size += 1

    def insert(self, index: int, value: T) -> None:
        if index <= 0:
            self.prepend(value)
            return
        if index >= self._size:
            self.append(value)
            return
        prev = self.head
        for _ in range(index - 1):
            prev = prev.next  # type: ignore[union-attr]
        prev.next = _LNode(value, prev.next)  # type: ignore[union-attr]
        self._size += 1

    def remove(self, value: T) -> bool:
        prev = None
        node = self.head
        while node:
            if node.value == value:
                if prev:
                    prev.next = node.next
                else:
                    self.head = node.next
                if node is self.tail:
                    self.tail = prev
                self._size -= 1
                return True
            prev, node = node, node.next
        return False

    def pop_front(self) -> T:
        if not self.head:
            raise IndexError("pop from empty list")
        node = self.head
        self.head = node.next
        if self.head is None:
            self.tail = None
        self._size -= 1
        return node.value

    def reverse(self) -> None:
        prev = None
        node = self.head
        self.tail = self.head
        while node:
            nxt = node.next
            node.next = prev
            prev, node = node, nxt
        self.head = prev

    def find_middle(self) -> Optional[T]:
        slow = fast = self.head
        while fast and fast.next:
            slow = slow.next  # type: ignore[union-attr]
            fast = fast.next.next
        return slow.value if slow else None

    def to_list(self) -> List[T]:
        return list(self)


class _DNode(Generic[T]):
    __slots__ = ("value", "prev", "next")

    def __init__(self, value: Optional[T] = None):
        self.value = value
        self.prev: Optional["_DNode[T]"] = None
        self.next: Optional["_DNode[T]"] = None


class DoublyLinkedList(Generic[T]):
    """Doubly linked list using sentinel nodes."""

    def __init__(self, items: Iterable[T] = ()):
        self._head: _DNode[T] = _DNode()
        self._tail: _DNode[T] = _DNode()
        self._head.next = self._tail
        self._tail.prev = self._head
        self._size = 0
        for item in items:
            self.append(item)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        node = self._head.next
        while node is not self._tail:
            yield node.value  # type: ignore[misc]
            node = node.next  # type: ignore[union-attr]

    def __reversed__(self) -> Iterator[T]:
        node = self._tail.prev
        while node is not self._head:
            yield node.value  # type: ignore[misc]
            node = node.prev  # type: ignore[union-attr]

    def __repr__(self) -> str:
        return "DoublyLinkedList([" + ", ".join(repr(v) for v in self) + "])"

    def _insert_between(self, value: T, left: _DNode[T], right: _DNode[T]) -> _DNode[T]:
        node = _DNode(value)
        node.prev, node.next = left, right
        left.next = node
        right.prev = node
        self._size += 1
        return node

    def append(self, value: T) -> _DNode[T]:
        return self._insert_between(value, self._tail.prev, self._tail)  # type: ignore[arg-type]

    def prepend(self, value: T) -> _DNode[T]:
        return self._insert_between(value, self._head, self._head.next)  # type: ignore[arg-type]

    def unlink(self, node: _DNode[T]) -> T:
        node.prev.next = node.next  # type: ignore[union-attr]
        node.next.prev = node.prev  # type: ignore[union-attr]
        self._size -= 1
        return node.value  # type: ignore[return-value]

    def pop_back(self) -> T:
        if self._size == 0:
            raise IndexError("pop from empty list")
        return self.unlink(self._tail.prev)  # type: ignore[arg-type]

    def pop_front(self) -> T:
        if self._size == 0:
            raise IndexError("pop from empty list")
        return self.unlink(self._head.next)  # type: ignore[arg-type]

    def move_to_front(self, node: _DNode[T]) -> None:
        node.prev.next = node.next  # type: ignore[union-attr]
        node.next.prev = node.prev  # type: ignore[union-attr]
        node.prev, node.next = self._head, self._head.next
        self._head.next.prev = node  # type: ignore[union-attr]
        self._head.next = node


class Stack(Generic[T]):
    def __init__(self, items: Iterable[T] = ()):
        self._data: List[T] = list(items)

    def push(self, item: T) -> None:
        self._data.append(item)

    def pop(self) -> T:
        if not self._data:
            raise IndexError("pop from empty stack")
        return self._data.pop()

    def peek(self) -> T:
        if not self._data:
            raise IndexError("peek at empty stack")
        return self._data[-1]

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __iter__(self) -> Iterator[T]:
        return reversed(self._data)

    def __repr__(self) -> str:
        return f"Stack({self._data!r})"


class Queue(Generic[T]):
    def __init__(self, items: Iterable[T] = ()):
        self._data: collections.deque = collections.deque(items)

    def enqueue(self, item: T) -> None:
        self._data.append(item)

    def dequeue(self) -> T:
        if not self._data:
            raise IndexError("dequeue from empty queue")
        return self._data.popleft()

    def peek(self) -> T:
        if not self._data:
            raise IndexError("peek at empty queue")
        return self._data[0]

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __iter__(self) -> Iterator[T]:
        return iter(self._data)

    def __repr__(self) -> str:
        return f"Queue({list(self._data)!r})"


class CircularBuffer(Generic[T]):
    """Fixed-size ring buffer that overwrites the oldest item when full."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._buf: List[Optional[T]] = [None] * capacity
        self._cap = capacity
        self._start = 0
        self._count = 0

    def push(self, item: T) -> None:
        end = (self._start + self._count) % self._cap
        self._buf[end] = item
        if self._count == self._cap:
            self._start = (self._start + 1) % self._cap
        else:
            self._count += 1

    def pop(self) -> T:
        if self._count == 0:
            raise IndexError("pop from empty buffer")
        item = self._buf[self._start]
        self._buf[self._start] = None
        self._start = (self._start + 1) % self._cap
        self._count -= 1
        return item  # type: ignore[return-value]

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[T]:
        for i in range(self._count):
            yield self._buf[(self._start + i) % self._cap]  # type: ignore[misc]

    def is_full(self) -> bool:
        return self._count == self._cap


class MinHeap(Generic[T]):
    """Binary min-heap with an optional key function."""

    def __init__(self, items: Iterable[T] = (), key: Callable[[T], Any] = lambda x: x):
        self._key = key
        self._data: List[T] = []
        for item in items:
            self.push(item)

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def push(self, item: T) -> None:
        self._data.append(item)
        self._sift_up(len(self._data) - 1)

    def pop(self) -> T:
        if not self._data:
            raise IndexError("pop from empty heap")
        self._swap(0, len(self._data) - 1)
        item = self._data.pop()
        if self._data:
            self._sift_down(0)
        return item

    def peek(self) -> T:
        if not self._data:
            raise IndexError("peek at empty heap")
        return self._data[0]

    def _swap(self, i: int, j: int) -> None:
        self._data[i], self._data[j] = self._data[j], self._data[i]

    def _sift_up(self, i: int) -> None:
        while i > 0:
            parent = (i - 1) // 2
            if self._key(self._data[i]) < self._key(self._data[parent]):
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i: int) -> None:
        n = len(self._data)
        while True:
            left, right = 2 * i + 1, 2 * i + 2
            smallest = i
            if left < n and self._key(self._data[left]) < self._key(self._data[smallest]):
                smallest = left
            if right < n and self._key(self._data[right]) < self._key(self._data[smallest]):
                smallest = right
            if smallest == i:
                return
            self._swap(i, smallest)
            i = smallest


class PriorityQueue(Generic[T]):
    """Stable priority queue: lower priority number comes out first."""

    def __init__(self) -> None:
        self._heap: List[Tuple[int, int, T]] = []
        self._counter = itertools.count()

    def push(self, item: T, priority: int = 0) -> None:
        heapq.heappush(self._heap, (priority, next(self._counter), item))

    def pop(self) -> T:
        if not self._heap:
            raise IndexError("pop from empty queue")
        return heapq.heappop(self._heap)[2]

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)


class TrieNode:
    __slots__ = ("children", "terminal", "count")

    def __init__(self) -> None:
        self.children: Dict[str, "TrieNode"] = {}
        self.terminal = False
        self.count = 0


class Trie:
    """Prefix tree for words."""

    def __init__(self, words: Iterable[str] = ()):
        self.root = TrieNode()
        self._size = 0
        for w in words:
            self.insert(w)

    def __len__(self) -> int:
        return self._size

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
            node.count += 1
        if not node.terminal:
            node.terminal = True
            self._size += 1

    def _walk(self, prefix: str) -> Optional[TrieNode]:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)  # type: ignore[assignment]
            if node is None:
                return None
        return node

    def contains(self, word: str) -> bool:
        node = self._walk(word)
        return bool(node and node.terminal)

    def starts_with(self, prefix: str) -> bool:
        return self._walk(prefix) is not None

    def count_prefix(self, prefix: str) -> int:
        node = self._walk(prefix)
        return node.count if node else 0

    def words_with_prefix(self, prefix: str, limit: Optional[int] = None) -> List[str]:
        node = self._walk(prefix)
        if node is None:
            return []
        out: List[str] = []

        def dfs(n: TrieNode, path: List[str]) -> None:
            if limit is not None and len(out) >= limit:
                return
            if n.terminal:
                out.append(prefix + "".join(path))
            for ch in sorted(n.children):
                path.append(ch)
                dfs(n.children[ch], path)
                path.pop()

        dfs(node, [])
        return out

    def delete(self, word: str) -> bool:
        if not self.contains(word):
            return False
        node = self.root
        for ch in word:
            nxt = node.children[ch]
            nxt.count -= 1
            if nxt.count == 0:
                del node.children[ch]
                self._size -= 1
                return True
            node = nxt
        node.terminal = False
        self._size -= 1
        return True


class _BSTNode(Generic[K, V]):
    __slots__ = ("key", "value", "left", "right")

    def __init__(self, key: K, value: V):
        self.key = key
        self.value = value
        self.left: Optional["_BSTNode[K, V]"] = None
        self.right: Optional["_BSTNode[K, V]"] = None


class BinarySearchTree(Generic[K, V]):
    """Plain (unbalanced) binary search tree map."""

    def __init__(self) -> None:
        self.root: Optional[_BSTNode[K, V]] = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: K) -> bool:
        return self._find(key) is not None

    def _find(self, key: K) -> Optional[_BSTNode[K, V]]:
        node = self.root
        while node:
            if key == node.key:
                return node
            node = node.left if key < node.key else node.right  # type: ignore[operator]
        return None

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        node = self._find(key)
        return node.value if node else default

    def put(self, key: K, value: V) -> None:
        if self.root is None:
            self.root = _BSTNode(key, value)
            self._size = 1
            return
        node = self.root
        while True:
            if key == node.key:
                node.value = value
                return
            if key < node.key:  # type: ignore[operator]
                if node.left is None:
                    node.left = _BSTNode(key, value)
                    self._size += 1
                    return
                node = node.left
            else:
                if node.right is None:
                    node.right = _BSTNode(key, value)
                    self._size += 1
                    return
                node = node.right

    def delete(self, key: K) -> bool:
        before = self._size
        self.root = self._delete(self.root, key)
        return self._size < before

    def _delete(self, node: Optional[_BSTNode[K, V]], key: K) -> Optional[_BSTNode[K, V]]:
        if node is None:
            return None
        if key < node.key:  # type: ignore[operator]
            node.left = self._delete(node.left, key)
        elif key > node.key:  # type: ignore[operator]
            node.right = self._delete(node.right, key)
        else:
            self._size -= 1
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left
            succ = node.right
            while succ.left:
                succ = succ.left
            node.key, node.value = succ.key, succ.value
            self._size += 1  # compensate: recursive delete decrements again
            node.right = self._delete(node.right, succ.key)
        return node

    def inorder(self) -> Iterator[Tuple[K, V]]:
        stack: List[_BSTNode[K, V]] = []
        node = self.root
        while stack or node:
            while node:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.key, node.value
            node = node.right

    def preorder(self) -> Iterator[K]:
        if not self.root:
            return
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node.key
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)

    def level_order(self) -> List[List[K]]:
        if not self.root:
            return []
        levels: List[List[K]] = []
        queue = collections.deque([self.root])
        while queue:
            level = []
            for _ in range(len(queue)):
                node = queue.popleft()
                level.append(node.key)
                if node.left:
                    queue.append(node.left)
                if node.right:
                    queue.append(node.right)
            levels.append(level)
        return levels

    def height(self) -> int:
        def h(n: Optional[_BSTNode[K, V]]) -> int:
            return 0 if n is None else 1 + max(h(n.left), h(n.right))

        return h(self.root)

    def min_key(self) -> K:
        if not self.root:
            raise ValueError("empty tree")
        node = self.root
        while node.left:
            node = node.left
        return node.key

    def max_key(self) -> K:
        if not self.root:
            raise ValueError("empty tree")
        node = self.root
        while node.right:
            node = node.right
        return node.key


class _AVLNode(Generic[K, V]):
    __slots__ = ("key", "value", "left", "right", "height")

    def __init__(self, key: K, value: V):
        self.key = key
        self.value = value
        self.left: Optional["_AVLNode[K, V]"] = None
        self.right: Optional["_AVLNode[K, V]"] = None
        self.height = 1


class AVLTree(Generic[K, V]):
    """Self-balancing binary search tree."""

    def __init__(self) -> None:
        self.root: Optional[_AVLNode[K, V]] = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @staticmethod
    def _h(n: Optional[_AVLNode[K, V]]) -> int:
        return n.height if n else 0

    def _update(self, n: _AVLNode[K, V]) -> None:
        n.height = 1 + max(self._h(n.left), self._h(n.right))

    def _balance(self, n: _AVLNode[K, V]) -> int:
        return self._h(n.left) - self._h(n.right)

    def _rot_right(self, y: _AVLNode[K, V]) -> _AVLNode[K, V]:
        x = y.left
        assert x is not None
        y.left = x.right
        x.right = y
        self._update(y)
        self._update(x)
        return x

    def _rot_left(self, x: _AVLNode[K, V]) -> _AVLNode[K, V]:
        y = x.right
        assert y is not None
        x.right = y.left
        y.left = x
        self._update(x)
        self._update(y)
        return y

    def _rebalance(self, n: _AVLNode[K, V]) -> _AVLNode[K, V]:
        self._update(n)
        b = self._balance(n)
        if b > 1:
            if self._balance(n.left) < 0:  # type: ignore[arg-type]
                n.left = self._rot_left(n.left)  # type: ignore[arg-type]
            return self._rot_right(n)
        if b < -1:
            if self._balance(n.right) > 0:  # type: ignore[arg-type]
                n.right = self._rot_right(n.right)  # type: ignore[arg-type]
            return self._rot_left(n)
        return n

    def put(self, key: K, value: V) -> None:
        self.root = self._put(self.root, key, value)

    def _put(self, n: Optional[_AVLNode[K, V]], key: K, value: V) -> _AVLNode[K, V]:
        if n is None:
            self._size += 1
            return _AVLNode(key, value)
        if key < n.key:  # type: ignore[operator]
            n.left = self._put(n.left, key, value)
        elif key > n.key:  # type: ignore[operator]
            n.right = self._put(n.right, key, value)
        else:
            n.value = value
            return n
        return self._rebalance(n)

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        n = self.root
        while n:
            if key == n.key:
                return n.value
            n = n.left if key < n.key else n.right  # type: ignore[operator]
        return default

    def __contains__(self, key: K) -> bool:
        sentinel = object()
        return self.get(key, sentinel) is not sentinel  # type: ignore[arg-type]

    def delete(self, key: K) -> bool:
        before = self._size
        self.root = self._delete(self.root, key)
        return self._size < before

    def _delete(self, n: Optional[_AVLNode[K, V]], key: K) -> Optional[_AVLNode[K, V]]:
        if n is None:
            return None
        if key < n.key:  # type: ignore[operator]
            n.left = self._delete(n.left, key)
        elif key > n.key:  # type: ignore[operator]
            n.right = self._delete(n.right, key)
        else:
            if n.left is None:
                self._size -= 1
                return n.right
            if n.right is None:
                self._size -= 1
                return n.left
            succ = n.right
            while succ.left:
                succ = succ.left
            n.key, n.value = succ.key, succ.value
            n.right = self._delete(n.right, succ.key)
        return self._rebalance(n)

    def items(self) -> Iterator[Tuple[K, V]]:
        def walk(n: Optional[_AVLNode[K, V]]) -> Iterator[Tuple[K, V]]:
            if n:
                yield from walk(n.left)
                yield n.key, n.value
                yield from walk(n.right)

        return walk(self.root)

    def height(self) -> int:
        return self._h(self.root)

    def is_balanced(self) -> bool:
        def check(n: Optional[_AVLNode[K, V]]) -> bool:
            if n is None:
                return True
            return abs(self._balance(n)) <= 1 and check(n.left) and check(n.right)

        return check(self.root)


class UnionFind:
    """Disjoint set union with path compression and union by size."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def component_size(self, x: int) -> int:
        return self.size[self.find(x)]


class LRUCache(Generic[K, V]):
    """Least-recently-used cache."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._data: "collections.OrderedDict[K, V]" = collections.OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: K, default: Optional[V] = None) -> Optional[V]:
        if key in self._data:
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]
        self.misses += 1
        return default

    def put(self, key: K, value: V) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: K) -> bool:
        return key in self._data

    def keys(self) -> List[K]:
        return list(self._data.keys())

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class BloomFilter:
    """Probabilistic set membership. False positives possible, no false negatives."""

    def __init__(self, expected_items: int = 1000, error_rate: float = 0.01):
        self.size = max(8, int(-expected_items * math.log(error_rate) / (math.log(2) ** 2)))
        self.hashes = max(1, int(self.size / expected_items * math.log(2)))
        self.bits = bytearray((self.size + 7) // 8)

    def _positions(self, item: str) -> Iterator[int]:
        h1 = hash((item, 1)) & 0xFFFFFFFF
        h2 = hash((item, 2)) & 0xFFFFFFFF
        for i in range(self.hashes):
            yield (h1 + i * h2) % self.size

    def add(self, item: str) -> None:
        for pos in self._positions(item):
            self.bits[pos // 8] |= 1 << (pos % 8)

    def __contains__(self, item: str) -> bool:
        return all(self.bits[p // 8] & (1 << (p % 8)) for p in self._positions(item))


class FenwickTree:
    """Binary indexed tree for prefix sums with point updates."""

    def __init__(self, size: int):
        self.n = size
        self.tree = [0] * (size + 1)

    @classmethod
    def from_list(cls, values: Sequence[int]) -> "FenwickTree":
        ft = cls(len(values))
        for i, v in enumerate(values):
            ft.add(i, v)
        return ft

    def add(self, index: int, delta: int) -> None:
        i = index + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def prefix_sum(self, index: int) -> int:
        """Sum of elements 0..index inclusive."""
        i = index + 1
        total = 0
        while i > 0:
            total += self.tree[i]
            i -= i & -i
        return total

    def range_sum(self, lo: int, hi: int) -> int:
        return self.prefix_sum(hi) - (self.prefix_sum(lo - 1) if lo > 0 else 0)


class SegmentTree:
    """Segment tree supporting range queries with any associative function."""

    def __init__(self, values: Sequence[int], func: Callable[[int, int], int] = min, identity: int = 10**18):
        self.n = len(values)
        self.func = func
        self.identity = identity
        self.tree = [identity] * (2 * self.n)
        for i, v in enumerate(values):
            self.tree[self.n + i] = v
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = func(self.tree[2 * i], self.tree[2 * i + 1])

    def update(self, index: int, value: int) -> None:
        i = index + self.n
        self.tree[i] = value
        while i > 1:
            i //= 2
            self.tree[i] = self.func(self.tree[2 * i], self.tree[2 * i + 1])

    def query(self, lo: int, hi: int) -> int:
        """Query the half-open range [lo, hi)."""
        result = self.identity
        lo += self.n
        hi += self.n
        while lo < hi:
            if lo & 1:
                result = self.func(result, self.tree[lo])
                lo += 1
            if hi & 1:
                hi -= 1
                result = self.func(result, self.tree[hi])
            lo //= 2
            hi //= 2
        return result


class SparseTable:
    """Static range-minimum queries in O(1) after O(n log n) setup."""

    def __init__(self, values: Sequence[int]):
        n = len(values)
        self.log = [0] * (n + 1)
        for i in range(2, n + 1):
            self.log[i] = self.log[i // 2] + 1
        self.table = [list(values)]
        j = 1
        while (1 << j) <= n:
            prev = self.table[j - 1]
            span = 1 << (j - 1)
            self.table.append([min(prev[i], prev[i + span]) for i in range(n - (1 << j) + 1)])
            j += 1

    def query_min(self, lo: int, hi: int) -> int:
        """Minimum of values[lo..hi] inclusive."""
        j = self.log[hi - lo + 1]
        return min(self.table[j][lo], self.table[j][hi - (1 << j) + 1])


class Graph:
    """Weighted graph stored as an adjacency map. Directed or undirected."""

    def __init__(self, directed: bool = False):
        self.directed = directed
        self.adj: Dict[Any, Dict[Any, float]] = collections.defaultdict(dict)

    def add_node(self, node: Any) -> None:
        self.adj.setdefault(node, {})

    def add_edge(self, u: Any, v: Any, weight: float = 1.0) -> None:
        self.adj[u][v] = weight
        self.adj.setdefault(v, {})
        if not self.directed:
            self.adj[v][u] = weight

    def remove_edge(self, u: Any, v: Any) -> None:
        self.adj[u].pop(v, None)
        if not self.directed:
            self.adj[v].pop(u, None)

    def nodes(self) -> List[Any]:
        return list(self.adj.keys())

    def edges(self) -> List[Tuple[Any, Any, float]]:
        seen = set()
        out = []
        for u, nbrs in self.adj.items():
            for v, w in nbrs.items():
                key = (u, v) if self.directed else frozenset((u, v))
                if key in seen:
                    continue
                seen.add(key)
                out.append((u, v, w))
        return out

    def neighbors(self, node: Any) -> List[Any]:
        return list(self.adj.get(node, {}).keys())

    def degree(self, node: Any) -> int:
        return len(self.adj.get(node, {}))

    def __len__(self) -> int:
        return len(self.adj)


class Matrix:
    """Small dense matrix class for teaching and quick calculations."""

    def __init__(self, rows: Sequence[Sequence[float]]):
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("rows must be non-empty and the same length")
        self.rows = [list(map(float, r)) for r in rows]
        self.n_rows = len(self.rows)
        self.n_cols = len(self.rows[0])

    @classmethod
    def identity(cls, n: int) -> "Matrix":
        return cls([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])

    @classmethod
    def zeros(cls, r: int, c: int) -> "Matrix":
        return cls([[0.0] * c for _ in range(r)])

    def __repr__(self) -> str:
        return "Matrix(" + repr(self.rows) + ")"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Matrix) and self.rows == other.rows

    def __add__(self, other: "Matrix") -> "Matrix":
        if (self.n_rows, self.n_cols) != (other.n_rows, other.n_cols):
            raise ValueError("shape mismatch")
        return Matrix([[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self.rows, other.rows)])

    def __sub__(self, other: "Matrix") -> "Matrix":
        if (self.n_rows, self.n_cols) != (other.n_rows, other.n_cols):
            raise ValueError("shape mismatch")
        return Matrix([[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(self.rows, other.rows)])

    def __mul__(self, other: Any) -> "Matrix":
        if isinstance(other, (int, float)):
            return Matrix([[v * other for v in r] for r in self.rows])
        if self.n_cols != other.n_rows:
            raise ValueError("shape mismatch for multiplication")
        cols = list(zip(*other.rows))
        return Matrix([[sum(a * b for a, b in zip(r, c)) for c in cols] for r in self.rows])

    def transpose(self) -> "Matrix":
        return Matrix([list(c) for c in zip(*self.rows)])

    def determinant(self) -> float:
        if self.n_rows != self.n_cols:
            raise ValueError("determinant needs a square matrix")
        n = self.n_rows
        a = [r[:] for r in self.rows]
        det = 1.0
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(a[r][i]))
            if abs(a[pivot][i]) < 1e-12:
                return 0.0
            if pivot != i:
                a[i], a[pivot] = a[pivot], a[i]
                det = -det
            det *= a[i][i]
            for r in range(i + 1, n):
                factor = a[r][i] / a[i][i]
                for c in range(i, n):
                    a[r][c] -= factor * a[i][c]
        return det

    def inverse(self) -> "Matrix":
        if self.n_rows != self.n_cols:
            raise ValueError("inverse needs a square matrix")
        n = self.n_rows
        a = [r[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, r in enumerate(self.rows)]
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(a[r][i]))
            if abs(a[pivot][i]) < 1e-12:
                raise ValueError("matrix is singular")
            a[i], a[pivot] = a[pivot], a[i]
            div = a[i][i]
            a[i] = [v / div for v in a[i]]
            for r in range(n):
                if r != i:
                    factor = a[r][i]
                    a[r] = [x - factor * y for x, y in zip(a[r], a[i])]
        return Matrix([r[n:] for r in a])

    def power(self, exponent: int) -> "Matrix":
        if self.n_rows != self.n_cols:
            raise ValueError("power needs a square matrix")
        result = Matrix.identity(self.n_rows)
        base = self
        while exponent > 0:
            if exponent & 1:
                result = result * base
            base = base * base
            exponent >>= 1
        return result

    def solve(self, b: Sequence[float]) -> List[float]:
        """Solve Ax = b using the inverse. Fine for small systems."""
        inv = self.inverse()
        col = Matrix([[v] for v in b])
        return [r[0] for r in (inv * col).rows]


class SortedList(Generic[T]):
    """Always-sorted list using bisect."""

    def __init__(self, items: Iterable[T] = ()):
        self._data: List[T] = sorted(items)

    def add(self, item: T) -> None:
        bisect.insort(self._data, item)

    def remove(self, item: T) -> None:
        i = bisect.bisect_left(self._data, item)
        if i == len(self._data) or self._data[i] != item:
            raise ValueError("item not in list")
        del self._data[i]

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, i: int) -> T:
        return self._data[i]

    def __iter__(self) -> Iterator[T]:
        return iter(self._data)

    def count_less_than(self, item: T) -> int:
        return bisect.bisect_left(self._data, item)

    def range(self, lo: T, hi: T) -> List[T]:
        return self._data[bisect.bisect_left(self._data, lo) : bisect.bisect_right(self._data, hi)]


class MultiSet(Generic[T]):
    """A set that counts duplicates."""

    def __init__(self, items: Iterable[T] = ()):
        self._counts: collections.Counter = collections.Counter(items)

    def add(self, item: T, n: int = 1) -> None:
        self._counts[item] += n

    def remove(self, item: T, n: int = 1) -> None:
        if self._counts[item] < n:
            raise KeyError(item)
        self._counts[item] -= n
        if self._counts[item] == 0:
            del self._counts[item]

    def count(self, item: T) -> int:
        return self._counts[item]

    def __len__(self) -> int:
        return sum(self._counts.values())

    def __contains__(self, item: object) -> bool:
        return self._counts[item] > 0  # type: ignore[index]

    def distinct(self) -> List[T]:
        return list(self._counts.keys())

    def most_common(self, n: Optional[int] = None) -> List[Tuple[T, int]]:
        return self._counts.most_common(n)


class EventEmitter:
    """Tiny publish/subscribe helper."""

    def __init__(self) -> None:
        self._handlers: Dict[str, List[Callable[..., None]]] = collections.defaultdict(list)

    def on(self, event: str, handler: Callable[..., None]) -> None:
        self._handlers[event].append(handler)

    def off(self, event: str, handler: Callable[..., None]) -> None:
        if handler in self._handlers[event]:
            self._handlers[event].remove(handler)

    def emit(self, event: str, *args: Any, **kwargs: Any) -> int:
        handlers = list(self._handlers.get(event, []))
        for h in handlers:
            h(*args, **kwargs)
        return len(handlers)


class RateLimiter:
    """Sliding window rate limiter. Pass a fake clock to test it."""

    def __init__(self, max_calls: int, per_seconds: float, clock: Callable[[], float] = time.monotonic):
        self.max_calls = max_calls
        self.per = per_seconds
        self.clock = clock
        self._calls: collections.deque = collections.deque()

    def allow(self) -> bool:
        now = self.clock()
        while self._calls and now - self._calls[0] >= self.per:
            self._calls.popleft()
        if len(self._calls) < self.max_calls:
            self._calls.append(now)
            return True
        return False


def memoize(func: Callable[..., T]) -> Callable[..., T]:
    cache: Dict[Any, T] = {}

    @functools.wraps(func)
    def wrapper(*args: Any) -> T:
        if args not in cache:
            cache[args] = func(*args)
        return cache[args]

    wrapper.cache = cache  # type: ignore[attr-defined]
    return wrapper


def timed(func: Callable[..., T]) -> Callable[..., Tuple[T, float]]:
    """Wrap a function so it returns (result, seconds)."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Tuple[T, float]:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        return result, time.perf_counter() - start

    return wrapper


def retry(times: int = 3, exceptions: Tuple[type, ...] = (Exception,)) -> Callable:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last: Optional[BaseException] = None
            for _ in range(times):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203
                    last = exc
            assert last is not None
            raise last

        return wrapper

    return decorator


# ===========================================================================
# SECTION 2A: SORTING
# ===========================================================================


def bubble_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    n = len(a)
    for i in range(n):
        swapped = False
        for j in range(n - 1 - i):
            if key(a[j]) > key(a[j + 1]):
                a[j], a[j + 1] = a[j + 1], a[j]
                swapped = True
        if not swapped:
            break
    return a


def selection_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    for i in range(len(a)):
        smallest = i
        for j in range(i + 1, len(a)):
            if key(a[j]) < key(a[smallest]):
                smallest = j
        a[i], a[smallest] = a[smallest], a[i]
    return a


def insertion_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    for i in range(1, len(a)):
        current = a[i]
        j = i - 1
        while j >= 0 and key(a[j]) > key(current):
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = current
    return a


def shell_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    gap = len(a) // 2
    while gap > 0:
        for i in range(gap, len(a)):
            temp = a[i]
            j = i
            while j >= gap and key(a[j - gap]) > key(temp):
                a[j] = a[j - gap]
                j -= gap
            a[j] = temp
        gap //= 2
    return a


def merge_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    if len(a) <= 1:
        return a
    mid = len(a) // 2
    left = merge_sort(a[:mid], key)
    right = merge_sort(a[mid:], key)
    merged: List[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def quick_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)

    def partition(lo: int, hi: int) -> int:
        mid = (lo + hi) // 2
        trio = sorted([(key(a[lo]), lo), (key(a[mid]), mid), (key(a[hi]), hi)], key=lambda t: t[0])
        pivot_index = trio[1][1]
        a[pivot_index], a[hi] = a[hi], a[pivot_index]
        pivot = key(a[hi])
        store = lo
        for i in range(lo, hi):
            if key(a[i]) < pivot:
                a[i], a[store] = a[store], a[i]
                store += 1
        a[store], a[hi] = a[hi], a[store]
        return store

    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo < hi:
            p = partition(lo, hi)
            stack.append((lo, p - 1))
            stack.append((p + 1, hi))
    return a


def heap_sort(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> List[T]:
    a = list(items)
    n = len(a)

    def sift_down(start: int, end: int) -> None:
        root = start
        while True:
            child = 2 * root + 1
            if child >= end:
                return
            if child + 1 < end and key(a[child]) < key(a[child + 1]):
                child += 1
            if key(a[root]) < key(a[child]):
                a[root], a[child] = a[child], a[root]
                root = child
            else:
                return

    for start in range(n // 2 - 1, -1, -1):
        sift_down(start, n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sift_down(0, end)
    return a


def counting_sort(values: Sequence[int]) -> List[int]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    counts = [0] * (hi - lo + 1)
    for v in values:
        counts[v - lo] += 1
    out: List[int] = []
    for offset, c in enumerate(counts):
        out.extend([offset + lo] * c)
    return out


def radix_sort(values: Sequence[int]) -> List[int]:
    """LSD radix sort for non-negative integers."""
    a = list(values)
    if not a:
        return a
    if min(a) < 0:
        raise ValueError("radix_sort supports non-negative integers only")
    exp = 1
    biggest = max(a)
    while biggest // exp > 0:
        buckets: List[List[int]] = [[] for _ in range(10)]
        for v in a:
            buckets[(v // exp) % 10].append(v)
        a = [v for b in buckets for v in b]
        exp *= 10
    return a


def bucket_sort(values: Sequence[float], buckets: int = 10) -> List[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if lo == hi:
        return list(values)
    span = (hi - lo) / buckets
    bins: List[List[float]] = [[] for _ in range(buckets)]
    for v in values:
        idx = min(int((v - lo) / span), buckets - 1)
        bins[idx].append(v)
    out: List[float] = []
    for b in bins:
        out.extend(insertion_sort(b))
    return out


def is_sorted(items: Sequence[T], key: Callable[[T], Any] = lambda x: x) -> bool:
    return all(key(items[i]) <= key(items[i + 1]) for i in range(len(items) - 1))


def count_inversions(values: Sequence[int]) -> int:
    """Number of pairs (i, j) with i < j and values[i] > values[j], via merge sort."""

    def sort_count(a: List[int]) -> Tuple[List[int], int]:
        if len(a) <= 1:
            return a, 0
        mid = len(a) // 2
        left, lc = sort_count(a[:mid])
        right, rc = sort_count(a[mid:])
        merged: List[int] = []
        i = j = 0
        cross = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                cross += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, lc + rc + cross

    return sort_count(list(values))[1]


def quickselect(values: Sequence[int], k: int, rng: Optional[random.Random] = None) -> int:
    """Return the k-th smallest element (0-based)."""
    if not 0 <= k < len(values):
        raise IndexError("k out of range")
    rng = rng or random.Random(0)
    a = list(values)
    while True:
        pivot = a[rng.randrange(len(a))]
        lows = [x for x in a if x < pivot]
        highs = [x for x in a if x > pivot]
        equal = len(a) - len(lows) - len(highs)
        if k < len(lows):
            a = lows
        elif k < len(lows) + equal:
            return pivot
        else:
            k -= len(lows) + equal
            a = highs


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("median of empty sequence")
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


# ===========================================================================
# SECTION 2B: SEARCHING
# ===========================================================================


def linear_search(items: Sequence[T], target: T) -> int:
    for i, v in enumerate(items):
        if v == target:
            return i
    return -1


def binary_search(items: Sequence[T], target: T) -> int:
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:  # type: ignore[operator]
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def lower_bound(items: Sequence[T], target: T) -> int:
    """First index whose value is >= target."""
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:  # type: ignore[operator]
            lo = mid + 1
        else:
            hi = mid
    return lo


def upper_bound(items: Sequence[T], target: T) -> int:
    """First index whose value is > target."""
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] <= target:  # type: ignore[operator]
            lo = mid + 1
        else:
            hi = mid
    return lo


def interpolation_search(values: Sequence[int], target: int) -> int:
    lo, hi = 0, len(values) - 1
    while lo <= hi and values[lo] <= target <= values[hi]:
        if values[hi] == values[lo]:
            return lo if values[lo] == target else -1
        pos = lo + (target - values[lo]) * (hi - lo) // (values[hi] - values[lo])
        if values[pos] == target:
            return pos
        if values[pos] < target:
            lo = pos + 1
        else:
            hi = pos - 1
    return -1


def exponential_search(items: Sequence[int], target: int) -> int:
    if not items:
        return -1
    if items[0] == target:
        return 0
    bound = 1
    while bound < len(items) and items[bound] <= target:
        bound *= 2
    lo, hi = bound // 2, min(bound, len(items) - 1)
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def ternary_search_max(f: Callable[[float], float], lo: float, hi: float, iterations: int = 200) -> float:
    """Find the x that maximises a unimodal function on [lo, hi]."""
    for _ in range(iterations):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    return (lo + hi) / 2


def bisect_root(f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-10) -> float:
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("f(lo) and f(hi) must have opposite signs")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        fm = f(mid)
        if fm == 0:
            return mid
        if flo * fm < 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def newton_sqrt(x: float, tol: float = 1e-12) -> float:
    if x < 0:
        raise ValueError("negative input")
    if x == 0:
        return 0.0
    guess = x if x >= 1 else 1.0
    while True:
        nxt = 0.5 * (guess + x / guess)
        if abs(nxt - guess) < tol * max(1.0, nxt):
            return nxt
        guess = nxt


def two_sum(values: Sequence[int], target: int) -> Optional[Tuple[int, int]]:
    seen: Dict[int, int] = {}
    for i, v in enumerate(values):
        if target - v in seen:
            return seen[target - v], i
        seen[v] = i
    return None


def three_sum(values: Sequence[int]) -> List[Tuple[int, int, int]]:
    a = sorted(values)
    out: List[Tuple[int, int, int]] = []
    for i in range(len(a) - 2):
        if i > 0 and a[i] == a[i - 1]:
            continue
        lo, hi = i + 1, len(a) - 1
        while lo < hi:
            s = a[i] + a[lo] + a[hi]
            if s == 0:
                out.append((a[i], a[lo], a[hi]))
                lo += 1
                hi -= 1
                while lo < hi and a[lo] == a[lo - 1]:
                    lo += 1
                while lo < hi and a[hi] == a[hi + 1]:
                    hi -= 1
            elif s < 0:
                lo += 1
            else:
                hi -= 1
    return out


def max_subarray(values: Sequence[int]) -> Tuple[int, int, int]:
    """Kadane's algorithm. Returns (best_sum, start, end) with inclusive end."""
    if not values:
        raise ValueError("empty input")
    best = cur = values[0]
    best_start = cur_start = 0
    best_end = 0
    for i in range(1, len(values)):
        if cur < 0:
            cur = values[i]
            cur_start = i
        else:
            cur += values[i]
        if cur > best:
            best, best_start, best_end = cur, cur_start, i
    return best, best_start, best_end


def sliding_window_max(values: Sequence[int], k: int) -> List[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    dq: collections.deque = collections.deque()
    out: List[int] = []
    for i, v in enumerate(values):
        while dq and values[dq[-1]] <= v:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(values[dq[0]])
    return out


# ===========================================================================
# SECTION 2C: GRAPH ALGORITHMS
# ===========================================================================


def bfs(graph: Graph, start: Any) -> List[Any]:
    seen = {start}
    order = []
    queue = collections.deque([start])
    while queue:
        node = queue.popleft()
        order.append(node)
        for nbr in graph.neighbors(node):
            if nbr not in seen:
                seen.add(nbr)
                queue.append(nbr)
    return order


def dfs(graph: Graph, start: Any) -> List[Any]:
    seen: Set[Any] = set()
    order: List[Any] = []
    stack = [start]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        order.append(node)
        for nbr in reversed(graph.neighbors(node)):
            if nbr not in seen:
                stack.append(nbr)
    return order


def shortest_path_unweighted(graph: Graph, src: Any, dst: Any) -> Optional[List[Any]]:
    prev: Dict[Any, Any] = {src: None}
    queue = collections.deque([src])
    while queue:
        node = queue.popleft()
        if node == dst:
            path = []
            while node is not None:
                path.append(node)
                node = prev[node]
            return path[::-1]
        for nbr in graph.neighbors(node):
            if nbr not in prev:
                prev[nbr] = node
                queue.append(nbr)
    return None


def dijkstra(graph: Graph, src: Any) -> Tuple[Dict[Any, float], Dict[Any, Any]]:
    dist: Dict[Any, float] = {n: math.inf for n in graph.nodes()}
    prev: Dict[Any, Any] = {}
    dist[src] = 0.0
    heap: List[Tuple[float, int, Any]] = [(0.0, 0, src)]
    counter = itertools.count(1)
    while heap:
        d, _, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in graph.adj[u].items():
            if w < 0:
                raise ValueError("dijkstra does not support negative weights")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, next(counter), v))
    return dist, prev


def reconstruct_path(prev: Dict[Any, Any], src: Any, dst: Any) -> Optional[List[Any]]:
    if dst != src and dst not in prev:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1]


def bellman_ford(graph: Graph, src: Any) -> Dict[Any, float]:
    dist = {n: math.inf for n in graph.nodes()}
    dist[src] = 0.0
    edges = []
    for u, nbrs in graph.adj.items():
        for v, w in nbrs.items():
            edges.append((u, v, w))
    for _ in range(len(dist) - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if dist[u] + w < dist[v]:
            raise ValueError("graph contains a negative cycle")
    return dist


def floyd_warshall(graph: Graph) -> Dict[Any, Dict[Any, float]]:
    nodes = graph.nodes()
    dist = {u: {v: math.inf for v in nodes} for u in nodes}
    for u in nodes:
        dist[u][u] = 0.0
        for v, w in graph.adj[u].items():
            dist[u][v] = min(dist[u][v], w)
    for k in nodes:
        for i in nodes:
            for j in nodes:
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
    return dist


def topological_sort(graph: Graph) -> List[Any]:
    """Kahn's algorithm. Raises ValueError when there is a cycle."""
    indegree = {n: 0 for n in graph.nodes()}
    for u in graph.adj:
        for v in graph.adj[u]:
            indegree[v] += 1
    queue = collections.deque(sorted((n for n, d in indegree.items() if d == 0), key=str))
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in sorted(graph.adj[u], key=str):
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)
    if len(order) != len(indegree):
        raise ValueError("graph has a cycle")
    return order


def has_cycle_directed(graph: Graph) -> bool:
    try:
        topological_sort(graph)
        return False
    except ValueError:
        return True


def connected_components(graph: Graph) -> List[List[Any]]:
    seen: Set[Any] = set()
    comps = []
    for n in graph.nodes():
        if n in seen:
            continue
        comp = bfs(graph, n)
        seen.update(comp)
        comps.append(comp)
    return comps


def strongly_connected_components(graph: Graph) -> List[List[Any]]:
    """Tarjan's algorithm, iterative."""
    index_counter = itertools.count()
    index: Dict[Any, int] = {}
    low: Dict[Any, int] = {}
    on_stack: Set[Any] = set()
    stack: List[Any] = []
    result: List[List[Any]] = []

    for root in graph.nodes():
        if root in index:
            continue
        work = [(root, iter(graph.neighbors(root)))]
        index[root] = low[root] = next(index_counter)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for nbr in it:
                if nbr not in index:
                    index[nbr] = low[nbr] = next(index_counter)
                    stack.append(nbr)
                    on_stack.add(nbr)
                    work.append((nbr, iter(graph.neighbors(nbr))))
                    advanced = True
                    break
                if nbr in on_stack:
                    low[node] = min(low[node], index[nbr])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                result.append(comp)
    return result


def kruskal_mst(graph: Graph) -> Tuple[float, List[Tuple[Any, Any, float]]]:
    nodes = graph.nodes()
    idx = {n: i for i, n in enumerate(nodes)}
    uf = UnionFind(len(nodes))
    total = 0.0
    chosen = []
    for u, v, w in sorted(graph.edges(), key=lambda e: e[2]):
        if uf.union(idx[u], idx[v]):
            total += w
            chosen.append((u, v, w))
    return total, chosen


def prim_mst(graph: Graph, start: Any) -> Tuple[float, List[Tuple[Any, Any, float]]]:
    seen = {start}
    counter = itertools.count()
    heap = [(w, next(counter), start, v) for v, w in graph.adj[start].items()]
    heapq.heapify(heap)
    total = 0.0
    chosen = []
    while heap and len(seen) < len(graph):
        w, _, u, v = heapq.heappop(heap)
        if v in seen:
            continue
        seen.add(v)
        total += w
        chosen.append((u, v, w))
        for nxt, nw in graph.adj[v].items():
            if nxt not in seen:
                heapq.heappush(heap, (nw, next(counter), v, nxt))
    return total, chosen


def is_bipartite(graph: Graph) -> bool:
    color: Dict[Any, int] = {}
    for start in graph.nodes():
        if start in color:
            continue
        color[start] = 0
        queue = collections.deque([start])
        while queue:
            u = queue.popleft()
            for v in graph.neighbors(u):
                if v not in color:
                    color[v] = 1 - color[u]
                    queue.append(v)
                elif color[v] == color[u]:
                    return False
    return True


def grid_shortest_path(grid: Sequence[str], start: Tuple[int, int], goal: Tuple[int, int]) -> int:
    """Shortest path on a grid where '#' is a wall. Returns -1 if unreachable."""
    rows, cols = len(grid), len(grid[0])
    queue = collections.deque([(start, 0)])
    seen = {start}
    while queue:
        (r, c), d = queue.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != "#" and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append(((nr, nc), d + 1))
    return -1


def count_islands(grid: Sequence[Sequence[int]]) -> int:
    if not grid:
        return 0
    rows, cols = len(grid), len(grid[0])
    seen = [[False] * cols for _ in range(rows)]
    count = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not seen[r][c]:
                count += 1
                stack = [(r, c)]
                seen[r][c] = True
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1 and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
    return count


def astar_grid(grid: Sequence[str], start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    rows, cols = len(grid), len(grid[0])

    def h(p: Tuple[int, int]) -> int:
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

    open_heap: List[Tuple[int, int, Tuple[int, int]]] = [(h(start), 0, start)]
    g = {start: 0}
    came: Dict[Tuple[int, int], Tuple[int, int]] = {}
    while open_heap:
        _, cost, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if cost > g.get(cur, math.inf):
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + dr, cur[1] + dc)
            if 0 <= nxt[0] < rows and 0 <= nxt[1] < cols and grid[nxt[0]][nxt[1]] != "#":
                ng = cost + 1
                if ng < g.get(nxt, math.inf):
                    g[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(open_heap, (ng + h(nxt), ng, nxt))
    return None


# ===========================================================================
# SECTION 2D: DYNAMIC PROGRAMMING
# ===========================================================================


def fibonacci(n: int) -> int:
    """Fast doubling, O(log n)."""
    if n < 0:
        raise ValueError("n must be non-negative")

    def fd(k: int) -> Tuple[int, int]:
        if k == 0:
            return 0, 1
        a, b = fd(k // 2)
        c = a * (2 * b - a)
        d = a * a + b * b
        return (d, c + d) if k % 2 else (c, d)

    return fd(n)[0]


def lcs(a: str, b: str) -> str:
    """Longest common subsequence."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    out = []
    i = j = 0
    while i < m and j < n:
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return "".join(out)


def longest_common_substring(a: str, b: str) -> str:
    best_len = best_end = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best_len:
                    best_len, best_end = cur[j], i
        prev = cur
    return a[best_end - best_len : best_end]


def lis(values: Sequence[int]) -> List[int]:
    """Longest strictly increasing subsequence in O(n log n)."""
    tails: List[int] = []
    tail_idx: List[int] = []
    parent = [-1] * len(values)
    for i, v in enumerate(values):
        pos = bisect.bisect_left(tails, v)
        if pos == len(tails):
            tails.append(v)
            tail_idx.append(i)
        else:
            tails[pos] = v
            tail_idx[pos] = i
        parent[i] = tail_idx[pos - 1] if pos > 0 else -1
    out: List[int] = []
    k = tail_idx[-1] if tail_idx else -1
    while k != -1:
        out.append(values[k])
        k = parent[k]
    return out[::-1]


def knapsack_01(weights: Sequence[int], values: Sequence[int], capacity: int) -> Tuple[int, List[int]]:
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if c >= w and dp[i - 1][c - w] + v > dp[i][c]:
                dp[i][c] = dp[i - 1][c - w] + v
    chosen = []
    c = capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    return dp[n][capacity], chosen[::-1]


def coin_change_min(coins: Sequence[int], amount: int) -> int:
    inf = amount + 1
    dp = [0] + [inf] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return dp[amount] if dp[amount] != inf else -1


def coin_change_ways(coins: Sequence[int], amount: int) -> int:
    dp = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1):
            dp[a] += dp[a - c]
    return dp[amount]


def edit_distance_ops(a: str, b: str) -> List[str]:
    """Return a list of operations that turn a into b."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops: List[str] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(f"replace {a[i - 1]!r} with {b[j - 1]!r}")
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(f"delete {a[i - 1]!r}")
            i -= 1
        else:
            ops.append(f"insert {b[j - 1]!r}")
            j -= 1
    return ops[::-1]


def matrix_chain_order(dims: Sequence[int]) -> int:
    """Minimum scalar multiplications to multiply a chain of matrices."""
    n = len(dims) - 1
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            dp[i][j] = min(
                dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1] for k in range(i, j)
            )
    return dp[0][n - 1] if n else 0


def longest_palindromic_substring(s: str) -> str:
    if not s:
        return ""
    best = (0, 1)
    for center in range(len(s)):
        for lo, hi in ((center, center), (center, center + 1)):
            while lo >= 0 and hi < len(s) and s[lo] == s[hi]:
                lo -= 1
                hi += 1
            if hi - lo - 1 > best[1] - best[0]:
                best = (lo + 1, hi)
    return s[best[0] : best[1]]


def partition_equal_subset(values: Sequence[int]) -> bool:
    total = sum(values)
    if total % 2:
        return False
    target = total // 2
    reachable = {0}
    for v in values:
        reachable |= {r + v for r in reachable if r + v <= target}
        if target in reachable:
            return True
    return target in reachable


def word_break(s: str, words: Iterable[str]) -> bool:
    dictionary = set(words)
    dp = [True] + [False] * len(s)
    for i in range(1, len(s) + 1):
        for j in range(i):
            if dp[j] and s[j:i] in dictionary:
                dp[i] = True
                break
    return dp[len(s)]


def pascal_triangle(rows: int) -> List[List[int]]:
    tri: List[List[int]] = []
    for r in range(rows):
        row = [1] * (r + 1)
        for c in range(1, r):
            row[c] = tri[r - 1][c - 1] + tri[r - 1][c]
        tri.append(row)
    return tri


def catalan(n: int) -> int:
    return math.comb(2 * n, n) // (n + 1)


# ===========================================================================
# SECTION 2E: NUMBER THEORY
# ===========================================================================


def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def lcm(a: int, b: int) -> int:
    return abs(a * b) // gcd(a, b) if a and b else 0


def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """Return (g, x, y) with a*x + b*y = g."""
    if b == 0:
        return a, 1, 0
    g, x, y = extended_gcd(b, a % b)
    return g, y, x - (a // b) * y


def mod_inverse(a: int, m: int) -> int:
    g, x, _ = extended_gcd(a % m, m)
    if g != 1:
        raise ValueError("inverse does not exist")
    return x % m


def mod_pow(base: int, exp: int, mod: int) -> int:
    result = 1
    base %= mod
    while exp > 0:
        if exp & 1:
            result = result * base % mod
        base = base * base % mod
        exp >>= 1
    return result


def sieve(limit: int) -> List[int]:
    if limit < 2:
        return []
    flags = bytearray([1]) * (limit + 1)
    flags[0] = flags[1] = 0
    for i in range(2, int(limit**0.5) + 1):
        if flags[i]:
            flags[i * i :: i] = bytearray(len(flags[i * i :: i]))
    return [i for i, f in enumerate(flags) if f]


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for 64-bit integers."""
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in small:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def prime_factors(n: int) -> Dict[int, int]:
    factors: Dict[int, int] = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors[n] = factors.get(n, 0) + 1
    return factors


def divisors(n: int) -> List[int]:
    small, large = [], []
    i = 1
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:
                large.append(n // i)
        i += 1
    return small + large[::-1]


def euler_totient(n: int) -> int:
    result = n
    for p in prime_factors(n):
        result -= result // p
    return result


def chinese_remainder(remainders: Sequence[int], moduli: Sequence[int]) -> int:
    x, m = 0, 1
    for r, mod in zip(remainders, moduli):
        g, p, _ = extended_gcd(m, mod)
        if (r - x) % g:
            raise ValueError("no solution")
        x += m * ((r - x) // g * p % (mod // g))
        m *= mod // g
        x %= m
    return x


def collatz_length(n: int) -> int:
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


def digits_sum(n: int) -> int:
    return sum(int(d) for d in str(abs(n)))


def to_base(n: int, base: int) -> str:
    if not 2 <= base <= 36:
        raise ValueError("base must be between 2 and 36")
    if n == 0:
        return "0"
    digits = string.digits + string.ascii_lowercase
    sign = "-" if n < 0 else ""
    n = abs(n)
    out = []
    while n:
        n, r = divmod(n, base)
        out.append(digits[r])
    return sign + "".join(reversed(out))


def perfect_numbers(limit: int) -> List[int]:
    return [n for n in range(2, limit + 1) if sum(divisors(n)) - n == n]


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if len(digits) < 2:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# ===========================================================================
# SECTION 2F: STRING ALGORITHMS
# ===========================================================================


def kmp_search(text: str, pattern: str) -> List[int]:
    """Return every starting index where pattern occurs in text."""
    if not pattern:
        return list(range(len(text) + 1))
    fail = [0] * len(pattern)
    k = 0
    for i in range(1, len(pattern)):
        while k and pattern[i] != pattern[k]:
            k = fail[k - 1]
        if pattern[i] == pattern[k]:
            k += 1
        fail[i] = k
    out = []
    k = 0
    for i, ch in enumerate(text):
        while k and ch != pattern[k]:
            k = fail[k - 1]
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):
            out.append(i - k + 1)
            k = fail[k - 1]
    return out


def rabin_karp(text: str, pattern: str) -> List[int]:
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1))
    if m > n:
        return []
    base, mod = 257, 1_000_000_007
    high = pow(base, m - 1, mod)
    ph = th = 0
    for i in range(m):
        ph = (ph * base + ord(pattern[i])) % mod
        th = (th * base + ord(text[i])) % mod
    out = []
    for i in range(n - m + 1):
        if ph == th and text[i : i + m] == pattern:
            out.append(i)
        if i < n - m:
            th = ((th - ord(text[i]) * high) * base + ord(text[i + m])) % mod
    return out


def z_function(s: str) -> List[int]:
    n = len(s)
    z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    if n:
        z[0] = n
    return z


def manacher(s: str) -> str:
    """Longest palindromic substring in linear time."""
    t = "^#" + "#".join(s) + "#$"
    p = [0] * len(t)
    center = right = 0
    for i in range(1, len(t) - 1):
        if i < right:
            p[i] = min(right - i, p[2 * center - i])
        while t[i + 1 + p[i]] == t[i - 1 - p[i]]:
            p[i] += 1
        if i + p[i] > right:
            center, right = i, i + p[i]
    best = max(range(len(p)), key=lambda i: p[i])
    start = (best - p[best]) // 2
    return s[start : start + p[best]]


def suffix_array(s: str) -> List[int]:
    return sorted(range(len(s)), key=lambda i: s[i:])


def huffman_codes(text: str) -> Dict[str, str]:
    if not text:
        return {}
    freq = collections.Counter(text)
    if len(freq) == 1:
        return {next(iter(freq)): "0"}
    heap: List[Tuple[int, int, Any]] = []
    counter = itertools.count()
    for ch, f in freq.items():
        heap.append((f, next(counter), ch))
    heapq.heapify(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, next(counter), (a, b)))
    codes: Dict[str, str] = {}

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, str):
            codes[node] = prefix
        else:
            walk(node[0], prefix + "0")
            walk(node[1], prefix + "1")

    walk(heap[0][2], "")
    return codes


def huffman_encode(text: str) -> Tuple[str, Dict[str, str]]:
    codes = huffman_codes(text)
    return "".join(codes[c] for c in text), codes


def huffman_decode(bits: str, codes: Dict[str, str]) -> str:
    reverse = {v: k for k, v in codes.items()}
    out, cur = [], ""
    for b in bits:
        cur += b
        if cur in reverse:
            out.append(reverse[cur])
            cur = ""
    return "".join(out)


def base64_encode(data: bytes) -> str:
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    out = []
    for i in range(0, len(data), 3):
        chunk = data[i : i + 3]
        pad = 3 - len(chunk)
        n = int.from_bytes(chunk + b"\x00" * pad, "big")
        chars = [alphabet[(n >> s) & 63] for s in (18, 12, 6, 0)]
        if pad:
            chars[-pad:] = "=" * pad
        out.extend(chars)
    return "".join(out)


def balanced_brackets(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: List[str] = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def evaluate_expression(expr: str) -> float:
    """Evaluate + - * / ^ and parentheses using the shunting-yard algorithm."""
    tokens = re.findall(r"\d+\.?\d*|[-+*/^()]", expr.replace(" ", ""))
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}
    right = {"^"}
    output: List[str] = []
    ops: List[str] = []
    prev: Optional[str] = None
    for tok in tokens:
        if re.fullmatch(r"\d+\.?\d*", tok):
            output.append(tok)
        elif tok == "(":
            ops.append(tok)
        elif tok == ")":
            while ops and ops[-1] != "(":
                output.append(ops.pop())
            if not ops:
                raise ValueError("mismatched parentheses")
            ops.pop()
        else:
            if tok == "-" and (prev is None or prev in prec or prev == "("):
                output.append("0")
            while (
                ops
                and ops[-1] != "("
                and (prec[ops[-1]] > prec[tok] or (prec[ops[-1]] == prec[tok] and tok not in right))
            ):
                output.append(ops.pop())
            ops.append(tok)
        prev = tok
    while ops:
        op = ops.pop()
        if op == "(":
            raise ValueError("mismatched parentheses")
        output.append(op)
    stack: List[float] = []
    for tok in output:
        if tok in prec:
            b, a = stack.pop(), stack.pop()
            if tok == "+":
                stack.append(a + b)
            elif tok == "-":
                stack.append(a - b)
            elif tok == "*":
                stack.append(a * b)
            elif tok == "/":
                if b == 0:
                    raise ZeroDivisionError("division by zero")
                stack.append(a / b)
            else:
                stack.append(a**b)
        else:
            stack.append(float(tok))
    if len(stack) != 1:
        raise ValueError("invalid expression")
    return stack[0]


# ===========================================================================
# SECTION 2G: COMBINATORICS AND PUZZLES
# ===========================================================================


def permutations_list(items: Sequence[T]) -> List[List[T]]:
    a = list(items)
    out: List[List[T]] = []

    def backtrack(k: int) -> None:
        if k == len(a):
            out.append(a[:])
            return
        for i in range(k, len(a)):
            a[k], a[i] = a[i], a[k]
            backtrack(k + 1)
            a[k], a[i] = a[i], a[k]

    backtrack(0)
    return out


def combinations_list(items: Sequence[T], r: int) -> List[List[T]]:
    out: List[List[T]] = []

    def backtrack(start: int, cur: List[T]) -> None:
        if len(cur) == r:
            out.append(cur[:])
            return
        for i in range(start, len(items)):
            cur.append(items[i])
            backtrack(i + 1, cur)
            cur.pop()

    backtrack(0, [])
    return out


def power_set(items: Sequence[T]) -> List[List[T]]:
    out: List[List[T]] = [[]]
    for item in items:
        out += [s + [item] for s in out]
    return out


def next_permutation(a: List[int]) -> bool:
    """Rearrange a into the next lexicographic permutation in place."""
    i = len(a) - 2
    while i >= 0 and a[i] >= a[i + 1]:
        i -= 1
    if i < 0:
        a.reverse()
        return False
    j = len(a) - 1
    while a[j] <= a[i]:
        j -= 1
    a[i], a[j] = a[j], a[i]
    a[i + 1 :] = reversed(a[i + 1 :])
    return True


def generate_parentheses(n: int) -> List[str]:
    out: List[str] = []

    def go(cur: str, open_: int, close: int) -> None:
        if len(cur) == 2 * n:
            out.append(cur)
            return
        if open_ < n:
            go(cur + "(", open_ + 1, close)
        if close < open_:
            go(cur + ")", open_, close + 1)

    go("", 0, 0)
    return out


def n_queens(n: int) -> List[List[int]]:
    """Every solution as a list of column positions per row."""
    solutions: List[List[int]] = []
    cols: Set[int] = set()
    d1: Set[int] = set()
    d2: Set[int] = set()
    placement: List[int] = []

    def place(r: int) -> None:
        if r == n:
            solutions.append(placement[:])
            return
        for c in range(n):
            if c in cols or r - c in d1 or r + c in d2:
                continue
            cols.add(c)
            d1.add(r - c)
            d2.add(r + c)
            placement.append(c)
            place(r + 1)
            placement.pop()
            cols.remove(c)
            d1.remove(r - c)
            d2.remove(r + c)

    place(0)
    return solutions


def solve_sudoku(board: List[List[int]]) -> bool:
    """Solve in place. Zeros are blanks. Returns True when solved."""

    def candidates(r: int, c: int) -> Set[int]:
        used = set(board[r]) | {board[i][c] for i in range(9)}
        br, bc = 3 * (r // 3), 3 * (c // 3)
        used |= {board[br + i][bc + j] for i in range(3) for j in range(3)}
        return set(range(1, 10)) - used

    best: Optional[Tuple[int, int, Set[int]]] = None
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                cand = candidates(r, c)
                if not cand:
                    return False
                if best is None or len(cand) < len(best[2]):
                    best = (r, c, cand)
    if best is None:
        return True
    r, c, cand = best
    for v in sorted(cand):
        board[r][c] = v
        if solve_sudoku(board):
            return True
    board[r][c] = 0
    return False


def tower_of_hanoi(n: int, src: str = "A", aux: str = "B", dst: str = "C") -> List[Tuple[str, str]]:
    if n == 0:
        return []
    return tower_of_hanoi(n - 1, src, dst, aux) + [(src, dst)] + tower_of_hanoi(n - 1, aux, src, dst)


def gray_code(n: int) -> List[int]:
    return [i ^ (i >> 1) for i in range(1 << n)]


def subset_sum_count(values: Sequence[int], target: int) -> int:
    dp: Dict[int, int] = {0: 1}
    for v in values:
        nxt = dict(dp)
        for s, c in dp.items():
            nxt[s + v] = nxt.get(s + v, 0) + c
        dp = nxt
    return dp.get(target, 0)


def game_of_life_step(cells: Set[Tuple[int, int]]) -> Set[Tuple[int, int]]:
    counts: collections.Counter = collections.Counter()
    for (r, c) in cells:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    counts[(r + dr, c + dc)] += 1
    return {p for p, n in counts.items() if n == 3 or (n == 2 and p in cells)}


def spiral_matrix(n: int) -> List[List[int]]:
    grid = [[0] * n for _ in range(n)]
    r = c = 0
    dr, dc = 0, 1
    for k in range(1, n * n + 1):
        grid[r][c] = k
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n) or grid[nr][nc]:
            dr, dc = dc, -dr
            nr, nc = r + dr, c + dc
        r, c = nr, nc
    return grid


def rotate_matrix(grid: Sequence[Sequence[int]]) -> List[List[int]]:
    """Rotate 90 degrees clockwise."""
    return [list(row) for row in zip(*grid[::-1])]


def monte_carlo_pi(samples: int = 100_000, seed: int = 1) -> float:
    rng = random.Random(seed)
    inside = sum(1 for _ in range(samples) if rng.random() ** 2 + rng.random() ** 2 <= 1)
    return 4 * inside / samples


def bin_packing_first_fit_decreasing(items: Sequence[float], capacity: float) -> List[List[float]]:
    bins: List[List[float]] = []
    space: List[float] = []
    for item in sorted(items, reverse=True):
        if item > capacity:
            raise ValueError("item larger than bin capacity")
        for i, s in enumerate(space):
            if item <= s:
                bins[i].append(item)
                space[i] -= item
                break
        else:
            bins.append([item])
            space.append(capacity - item)
    return bins


def interval_merge(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def meeting_rooms_needed(intervals: Sequence[Tuple[int, int]]) -> int:
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    best = cur = 0
    for _, delta in events:
        cur += delta
        best = max(best, cur)
    return best


# ===========================================================================
# SECTION 3A: KENYAN FORMATS AND MONEY HELPERS
# ===========================================================================

_KE_PHONE_RE = re.compile(r"^(?:\+?254|0)?([17]\d{8})$")
_KRA_PIN_RE = re.compile(r"^[AP]\d{9}[A-Z]$")
_ID_RE = re.compile(r"^\d{7,8}$")


def normalize_ke_phone(raw: str) -> str:
    """Return a Kenyan mobile number as +2547XXXXXXXX or +2541XXXXXXXX."""
    cleaned = re.sub(r"[\s\-()]", "", raw)
    m = _KE_PHONE_RE.match(cleaned)
    if not m:
        raise ValueError(f"not a valid Kenyan mobile number: {raw!r}")
    return "+254" + m.group(1)


def is_valid_kra_pin(pin: str) -> bool:
    """Format check only: a letter A or P, nine digits, then a letter."""
    return bool(_KRA_PIN_RE.match(pin.strip().upper()))


def is_valid_national_id(value: str) -> bool:
    """Format check only. It does not confirm that the ID exists."""
    return bool(_ID_RE.match(value.strip()))


def format_kes(amount: Any, symbol: str = "KES") -> str:
    """Format an amount as for example KES 1,250,000.50."""
    d = decimal.Decimal(str(amount)).quantize(decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP)
    return f"{symbol} {d:,.2f}"


def parse_money(text: str) -> decimal.Decimal:
    """Parse text such as 'KES 1,250.50' or '1250' into a Decimal."""
    cleaned = re.sub(r"[^\d.\-]", "", text)
    if not cleaned or cleaned in {"-", "."}:
        raise ValueError(f"cannot read an amount from {text!r}")
    return decimal.Decimal(cleaned).quantize(decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP)


def vat_amount(net: Any, rate: Any = "0.16") -> decimal.Decimal:
    """VAT on a net amount. The default rate is 16 percent."""
    return (decimal.Decimal(str(net)) * decimal.Decimal(str(rate))).quantize(
        decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP
    )


def amount_in_words_kes(amount: Any) -> str:
    """Spell an amount for a cheque or invoice, for example 'one thousand shillings and fifty cents only'."""
    d = decimal.Decimal(str(amount)).quantize(decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP)
    shillings = int(d)
    cents = int((d - shillings) * 100)
    text = f"{number_to_words(shillings)} shillings"
    if cents:
        text += f" and {number_to_words(cents)} cents"
    return text + " only"


def business_days_between(start: datetime.date, end: datetime.date, holidays: Iterable[datetime.date] = ()) -> int:
    """Count weekdays from start up to but not including end, skipping listed holidays."""
    skip = set(holidays)
    days = 0
    cur = start
    step = datetime.timedelta(days=1)
    while cur < end:
        if cur.weekday() < 5 and cur not in skip:
            days += 1
        cur += step
    return days


def add_business_days(start: datetime.date, n: int, holidays: Iterable[datetime.date] = ()) -> datetime.date:
    skip = set(holidays)
    cur = start
    step = datetime.timedelta(days=1 if n >= 0 else -1)
    remaining = abs(n)
    while remaining:
        cur += step
        if cur.weekday() < 5 and cur not in skip:
            remaining -= 1
    return cur


def parse_date(text: str) -> datetime.date:
    """Accept 2026-12-07, 07/12/2026 (day first) or 7 Dec 2026."""
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {text!r}")


# ===========================================================================
# SECTION 3B: DOMAIN MODEL
# ===========================================================================


class MatterStatus(str, enum.Enum):
    OPEN = "open"
    ON_HOLD = "on_hold"
    CLOSED = "closed"


class InvoiceStatus(str, enum.Enum):
    DRAFT = "draft"
    SENT = "sent"
    PAID = "paid"
    VOID = "void"


@dataclasses.dataclass
class Client:
    id: Optional[int]
    name: str
    phone: str = ""
    email: str = ""
    kra_pin: str = ""
    notes: str = ""


@dataclasses.dataclass
class Matter:
    id: Optional[int]
    client_id: int
    title: str
    court: str = ""
    case_number: str = ""
    status: MatterStatus = MatterStatus.OPEN
    opened_on: str = ""
    closed_on: str = ""


@dataclasses.dataclass
class TimeEntry:
    id: Optional[int]
    matter_id: int
    work_date: str
    minutes: int
    description: str
    rate_per_hour: str  # stored as text so Decimal precision survives


@dataclasses.dataclass
class Deadline:
    id: Optional[int]
    matter_id: int
    due_date: str
    description: str
    done: bool = False


@dataclasses.dataclass
class Invoice:
    id: Optional[int]
    matter_id: int
    number: str
    issued_on: str
    net_amount: str
    vat_amount: str
    status: InvoiceStatus = InvoiceStatus.DRAFT

    @property
    def total(self) -> decimal.Decimal:
        return decimal.Decimal(self.net_amount) + decimal.Decimal(self.vat_amount)


class NotFound(LookupError):
    pass


SCHEMA = """
CREATE TABLE IF NOT EXISTS clients (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL DEFAULT '',
    kra_pin TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS matters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id INTEGER NOT NULL REFERENCES clients(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    court TEXT NOT NULL DEFAULT '',
    case_number TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    opened_on TEXT NOT NULL DEFAULT '',
    closed_on TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS time_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    matter_id INTEGER NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    work_date TEXT NOT NULL,
    minutes INTEGER NOT NULL CHECK (minutes > 0),
    description TEXT NOT NULL,
    rate_per_hour TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deadlines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    matter_id INTEGER NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    due_date TEXT NOT NULL,
    description TEXT NOT NULL,
    done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS invoices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    matter_id INTEGER NOT NULL REFERENCES matters(id) ON DELETE CASCADE,
    number TEXT NOT NULL UNIQUE,
    issued_on TEXT NOT NULL,
    net_amount TEXT NOT NULL,
    vat_amount TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft'
);
CREATE INDEX IF NOT EXISTS idx_matters_client ON matters(client_id);
CREATE INDEX IF NOT EXISTS idx_time_matter ON time_entries(matter_id);
CREATE INDEX IF NOT EXISTS idx_deadlines_due ON deadlines(due_date);
"""


class CaseRepository:
    """All database access for the matter manager lives here."""

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "CaseRepository":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---- clients ----------------------------------------------------------

    def add_client(self, name: str, phone: str = "", email: str = "", kra_pin: str = "", notes: str = "") -> Client:
        name = name.strip()
        if not name:
            raise ValueError("client name is required")
        if phone:
            phone = normalize_ke_phone(phone)
        if kra_pin:
            kra_pin = kra_pin.strip().upper()
            if not is_valid_kra_pin(kra_pin):
                raise ValueError(f"invalid KRA PIN format: {kra_pin!r}")
        if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            raise ValueError(f"invalid email address: {email!r}")
        cur = self.conn.execute(
            "INSERT INTO clients (name, phone, email, kra_pin, notes) VALUES (?, ?, ?, ?, ?)",
            (name, phone, email, kra_pin, notes),
        )
        self.conn.commit()
        return Client(cur.lastrowid, name, phone, email, kra_pin, notes)

    def get_client(self, client_id: int) -> Client:
        row = self.conn.execute("SELECT * FROM clients WHERE id = ?", (client_id,)).fetchone()
        if not row:
            raise NotFound(f"client {client_id} not found")
        return Client(**dict(row))

    def list_clients(self, search: str = "") -> List[Client]:
        like = f"%{search.strip()}%"
        rows = self.conn.execute(
            "SELECT * FROM clients WHERE name LIKE ? OR phone LIKE ? OR email LIKE ? ORDER BY name COLLATE NOCASE",
            (like, like, like),
        ).fetchall()
        return [Client(**dict(r)) for r in rows]

    def update_client(self, client_id: int, **changes: str) -> Client:
        allowed = {"name", "phone", "email", "kra_pin", "notes"}
        bad = set(changes) - allowed
        if bad:
            raise ValueError(f"cannot update fields: {sorted(bad)}")
        if not changes:
            return self.get_client(client_id)
        if "phone" in changes and changes["phone"]:
            changes["phone"] = normalize_ke_phone(changes["phone"])
        if "kra_pin" in changes and changes["kra_pin"]:
            changes["kra_pin"] = changes["kra_pin"].strip().upper()
            if not is_valid_kra_pin(changes["kra_pin"]):
                raise ValueError("invalid KRA PIN format")
        self.get_client(client_id)
        sets = ", ".join(f"{k} = ?" for k in changes)
        self.conn.execute(f"UPDATE clients SET {sets} WHERE id = ?", (*changes.values(), client_id))
        self.conn.commit()
        return self.get_client(client_id)

    def delete_client(self, client_id: int) -> None:
        self.get_client(client_id)
        self.conn.execute("DELETE FROM clients WHERE id = ?", (client_id,))
        self.conn.commit()

    # ---- matters ----------------------------------------------------------

    def add_matter(
        self,
        client_id: int,
        title: str,
        court: str = "",
        case_number: str = "",
        opened_on: Optional[datetime.date] = None,
    ) -> Matter:
        self.get_client(client_id)
        title = title.strip()
        if not title:
            raise ValueError("matter title is required")
        opened = (opened_on or datetime.date.today()).isoformat()
        cur = self.conn.execute(
            "INSERT INTO matters (client_id, title, court, case_number, status, opened_on) VALUES (?, ?, ?, ?, ?, ?)",
            (client_id, title, court, case_number, MatterStatus.OPEN.value, opened),
        )
        self.conn.commit()
        return self.get_matter(cur.lastrowid)

    def get_matter(self, matter_id: int) -> Matter:
        row = self.conn.execute("SELECT * FROM matters WHERE id = ?", (matter_id,)).fetchone()
        if not row:
            raise NotFound(f"matter {matter_id} not found")
        data = dict(row)
        data["status"] = MatterStatus(data["status"])
        return Matter(**data)

    def list_matters(self, client_id: Optional[int] = None, status: Optional[MatterStatus] = None) -> List[Matter]:
        sql = "SELECT * FROM matters WHERE 1=1"
        params: List[Any] = []
        if client_id is not None:
            sql += " AND client_id = ?"
            params.append(client_id)
        if status is not None:
            sql += " AND status = ?"
            params.append(status.value)
        sql += " ORDER BY opened_on DESC, id DESC"
        out = []
        for row in self.conn.execute(sql, params).fetchall():
            data = dict(row)
            data["status"] = MatterStatus(data["status"])
            out.append(Matter(**data))
        return out

    def set_matter_status(self, matter_id: int, status: MatterStatus, on: Optional[datetime.date] = None) -> Matter:
        self.get_matter(matter_id)
        closed_on = (on or datetime.date.today()).isoformat() if status is MatterStatus.CLOSED else ""
        self.conn.execute(
            "UPDATE matters SET status = ?, closed_on = ? WHERE id = ?", (status.value, closed_on, matter_id)
        )
        self.conn.commit()
        return self.get_matter(matter_id)

    # ---- time entries -----------------------------------------------------

    def add_time(
        self,
        matter_id: int,
        minutes: int,
        description: str,
        rate_per_hour: Any,
        work_date: Optional[datetime.date] = None,
    ) -> TimeEntry:
        matter = self.get_matter(matter_id)
        if matter.status is MatterStatus.CLOSED:
            raise ValueError("cannot record time against a closed matter")
        if minutes <= 0:
            raise ValueError("minutes must be positive")
        rate = parse_money(str(rate_per_hour))
        if rate < 0:
            raise ValueError("rate cannot be negative")
        when = (work_date or datetime.date.today()).isoformat()
        cur = self.conn.execute(
            "INSERT INTO time_entries (matter_id, work_date, minutes, description, rate_per_hour) VALUES (?, ?, ?, ?, ?)",
            (matter_id, when, minutes, description.strip(), str(rate)),
        )
        self.conn.commit()
        return TimeEntry(cur.lastrowid, matter_id, when, minutes, description.strip(), str(rate))

    def list_time(self, matter_id: int) -> List[TimeEntry]:
        rows = self.conn.execute(
            "SELECT * FROM time_entries WHERE matter_id = ? ORDER BY work_date, id", (matter_id,)
        ).fetchall()
        return [TimeEntry(**dict(r)) for r in rows]

    @staticmethod
    def entry_value(entry: TimeEntry) -> decimal.Decimal:
        hours = decimal.Decimal(entry.minutes) / decimal.Decimal(60)
        return (hours * decimal.Decimal(entry.rate_per_hour)).quantize(
            decimal.Decimal("0.01"), rounding=decimal.ROUND_HALF_UP
        )

    def unbilled_total(self, matter_id: int) -> decimal.Decimal:
        total = sum((self.entry_value(e) for e in self.list_time(matter_id)), decimal.Decimal("0.00"))
        billed = sum(
            (decimal.Decimal(i.net_amount) for i in self.list_invoices(matter_id) if i.status is not InvoiceStatus.VOID),
            decimal.Decimal("0.00"),
        )
        return (total - billed).quantize(decimal.Decimal("0.01"))

    # ---- deadlines --------------------------------------------------------

    def add_deadline(self, matter_id: int, due: datetime.date, description: str) -> Deadline:
        self.get_matter(matter_id)
        cur = self.conn.execute(
            "INSERT INTO deadlines (matter_id, due_date, description) VALUES (?, ?, ?)",
            (matter_id, due.isoformat(), description.strip()),
        )
        self.conn.commit()
        return Deadline(cur.lastrowid, matter_id, due.isoformat(), description.strip(), False)

    def complete_deadline(self, deadline_id: int) -> None:
        cur = self.conn.execute("UPDATE deadlines SET done = 1 WHERE id = ?", (deadline_id,))
        if cur.rowcount == 0:
            raise NotFound(f"deadline {deadline_id} not found")
        self.conn.commit()

    def upcoming_deadlines(self, within_days: int = 14, today: Optional[datetime.date] = None) -> List[Deadline]:
        today = today or datetime.date.today()
        limit = today + datetime.timedelta(days=within_days)
        rows = self.conn.execute(
            "SELECT * FROM deadlines WHERE done = 0 AND due_date <= ? ORDER BY due_date, id", (limit.isoformat(),)
        ).fetchall()
        return [Deadline(r["id"], r["matter_id"], r["due_date"], r["description"], bool(r["done"])) for r in rows]

    def overdue_deadlines(self, today: Optional[datetime.date] = None) -> List[Deadline]:
        today = today or datetime.date.today()
        rows = self.conn.execute(
            "SELECT * FROM deadlines WHERE done = 0 AND due_date < ? ORDER BY due_date", (today.isoformat(),)
        ).fetchall()
        return [Deadline(r["id"], r["matter_id"], r["due_date"], r["description"], bool(r["done"])) for r in rows]

    # ---- invoices ---------------------------------------------------------

    def _next_invoice_number(self, year: int) -> str:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM invoices WHERE number LIKE ?", (f"INV-{year}-%",)
        ).fetchone()
        return f"INV-{year}-{row['n'] + 1:04d}"

    def create_invoice(
        self,
        matter_id: int,
        issued_on: Optional[datetime.date] = None,
        vat_rate: Any = "0.16",
    ) -> Invoice:
        self.get_matter(matter_id)
        net = self.unbilled_total(matter_id)
        if net <= 0:
            raise ValueError("nothing to bill for this matter")
        issued = issued_on or datetime.date.today()
        vat = vat_amount(net, vat_rate)
        number = self._next_invoice_number(issued.year)
        cur = self.conn.execute(
            "INSERT INTO invoices (matter_id, number, issued_on, net_amount, vat_amount, status) VALUES (?, ?, ?, ?, ?, ?)",
            (matter_id, number, issued.isoformat(), str(net), str(vat), InvoiceStatus.DRAFT.value),
        )
        self.conn.commit()
        return self.get_invoice(cur.lastrowid)

    def get_invoice(self, invoice_id: int) -> Invoice:
        row = self.conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if not row:
            raise NotFound(f"invoice {invoice_id} not found")
        data = dict(row)
        data["status"] = InvoiceStatus(data["status"])
        return Invoice(**data)

    def list_invoices(self, matter_id: Optional[int] = None) -> List[Invoice]:
        if matter_id is None:
            rows = self.conn.execute("SELECT * FROM invoices ORDER BY id").fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM invoices WHERE matter_id = ? ORDER BY id", (matter_id,)).fetchall()
        out = []
        for row in rows:
            data = dict(row)
            data["status"] = InvoiceStatus(data["status"])
            out.append(Invoice(**data))
        return out

    _ALLOWED_TRANSITIONS = {
        InvoiceStatus.DRAFT: {InvoiceStatus.SENT, InvoiceStatus.VOID},
        InvoiceStatus.SENT: {InvoiceStatus.PAID, InvoiceStatus.VOID},
        InvoiceStatus.PAID: set(),
        InvoiceStatus.VOID: set(),
    }

    def set_invoice_status(self, invoice_id: int, new_status: InvoiceStatus) -> Invoice:
        inv = self.get_invoice(invoice_id)
        if new_status not in self._ALLOWED_TRANSITIONS[inv.status]:
            raise ValueError(f"cannot move an invoice from {inv.status.value} to {new_status.value}")
        self.conn.execute("UPDATE invoices SET status = ? WHERE id = ?", (new_status.value, invoice_id))
        self.conn.commit()
        return self.get_invoice(invoice_id)

    def outstanding_balance(self) -> decimal.Decimal:
        total = decimal.Decimal("0.00")
        for inv in self.list_invoices():
            if inv.status is InvoiceStatus.SENT:
                total += inv.total
        return total

    # ---- reports ----------------------------------------------------------

    def matter_summary(self, matter_id: int) -> Dict[str, Any]:
        matter = self.get_matter(matter_id)
        client = self.get_client(matter.client_id)
        entries = self.list_time(matter_id)
        minutes = sum(e.minutes for e in entries)
        value = sum((self.entry_value(e) for e in entries), decimal.Decimal("0.00"))
        invoices = self.list_invoices(matter_id)
        return {
            "matter": matter.title,
            "client": client.name,
            "status": matter.status.value,
            "court": matter.court,
            "case_number": matter.case_number,
            "hours": round(minutes / 60, 2),
            "time_value": format_kes(value),
            "unbilled": format_kes(self.unbilled_total(matter_id)),
            "invoices": [(i.number, i.status.value, format_kes(i.total)) for i in invoices],
        }

    def export_time_csv(self, matter_id: int) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["date", "minutes", "description", "rate_per_hour", "value"])
        for e in self.list_time(matter_id):
            writer.writerow([e.work_date, e.minutes, e.description, e.rate_per_hour, str(self.entry_value(e))])
        return buf.getvalue()

    def export_all_json(self) -> str:
        data = {
            "clients": [dict(r) for r in self.conn.execute("SELECT * FROM clients ORDER BY id")],
            "matters": [dict(r) for r in self.conn.execute("SELECT * FROM matters ORDER BY id")],
            "time_entries": [dict(r) for r in self.conn.execute("SELECT * FROM time_entries ORDER BY id")],
            "deadlines": [dict(r) for r in self.conn.execute("SELECT * FROM deadlines ORDER BY id")],
            "invoices": [dict(r) for r in self.conn.execute("SELECT * FROM invoices ORDER BY id")],
        }
        return json.dumps(data, indent=2, ensure_ascii=False)


def render_invoice_text(repo: CaseRepository, invoice_id: int, firm_name: str = "Your Firm Name") -> str:
    """Plain-text invoice, suitable for pasting into a template or an email."""
    inv = repo.get_invoice(invoice_id)
    matter = repo.get_matter(inv.matter_id)
    client = repo.get_client(matter.client_id)
    lines = [
        firm_name.upper(),
        "=" * 60,
        f"INVOICE {inv.number}",
        f"Date: {inv.issued_on}",
        f"Client: {client.name}",
    ]
    if client.kra_pin:
        lines.append(f"Client PIN: {client.kra_pin}")
    lines.append(f"Matter: {matter.title}")
    if matter.case_number:
        lines.append(f"Case No.: {matter.case_number} ({matter.court})")
    lines += ["-" * 60, f"{'Date':<12}{'Time':>8}  Description", "-" * 60]
    for e in repo.list_time(inv.matter_id):
        hours, mins = divmod(e.minutes, 60)
        lines.append(f"{e.work_date:<12}{f'{hours}h{mins:02d}':>8}  {truncate(e.description, 38)}")
    lines += [
        "-" * 60,
        f"{'Professional fees':<40}{format_kes(inv.net_amount):>20}",
        f"{'VAT':<40}{format_kes(inv.vat_amount):>20}",
        f"{'TOTAL':<40}{format_kes(inv.total):>20}",
        "",
        f"Amount in words: {amount_in_words_kes(inv.total).capitalize()}",
        f"Status: {inv.status.value}",
    ]
    return "\n".join(lines)


# ===========================================================================
# SECTION 3C: DEMO DATA
# ===========================================================================


def build_demo_repository() -> CaseRepository:
    """An in-memory database filled with made-up sample data."""
    repo = CaseRepository(":memory:")
    c1 = repo.add_client("Wanjiru Holdings Ltd", phone="0712 345 678", email="accounts@wanjiru.example", kra_pin="P051234567K")
    c2 = repo.add_client("Otieno Brothers", phone="+254 733 000 111", email="otieno@example.com")
    m1 = repo.add_matter(c1.id, "Recovery of unpaid supplies", court="Milimani Commercial Court", case_number="HCCOMM E123 of 2026",
                         opened_on=datetime.date(2026, 3, 2))
    m2 = repo.add_matter(c2.id, "Boundary dispute", court="ELC Nakuru", case_number="ELC E045 of 2026",
                         opened_on=datetime.date(2026, 5, 18))
    repo.add_time(m1.id, 90, "Drafting plaint and verifying affidavit", "15000", datetime.date(2026, 3, 4))
    repo.add_time(m1.id, 45, "Client conference", "15000", datetime.date(2026, 3, 9))
    repo.add_time(m1.id, 150, "Preparing list of documents", "15000", datetime.date(2026, 3, 16))
    repo.add_time(m2.id, 60, "Site visit and inspection", "12000", datetime.date(2026, 5, 25))
    repo.add_deadline(m1.id, datetime.date(2026, 12, 10), "File submissions")
    repo.add_deadline(m1.id, datetime.date(2026, 12, 3), "Serve hearing notice")
    repo.add_deadline(m2.id, datetime.date(2026, 12, 20), "Mention date")
    return repo


# ===========================================================================
# SECTION 3D: UNIT TESTS
# ===========================================================================


class TestText(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("  Hello, World! 2026 "), "hello-world-2026")

    def test_title_case(self):
        self.assertEqual(title_case("the law of contract in kenya"), "The Law of Contract in Kenya")

    def test_palindrome(self):
        self.assertTrue(is_palindrome("A man, a plan, a canal: Panama"))
        self.assertFalse(is_palindrome("legal"))

    def test_caesar_roundtrip(self):
        msg = "Attack at Dawn!"
        self.assertEqual(caesar_cipher(caesar_cipher(msg, 5), -5), msg)

    def test_vigenere_roundtrip(self):
        msg = "Meet me at noon"
        enc = vigenere_cipher(msg, "key")
        self.assertNotEqual(enc, msg)
        self.assertEqual(vigenere_cipher(enc, "key", decrypt=True), msg)

    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("same", "same"), 0)

    def test_hamming(self):
        self.assertEqual(hamming("karolin", "kathrin"), 3)
        with self.assertRaises(ValueError):
            hamming("a", "bb")

    def test_prefix_and_anagrams(self):
        self.assertEqual(longest_common_prefix(["flower", "flow", "flight"]), "fl")
        self.assertTrue(is_anagram("Listen", "Silent"))
        self.assertEqual(sorted(map(sorted, group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]))),
                         [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]])

    def test_case_conversion(self):
        self.assertEqual(camel_to_snake("myHTTPServerName"), "my_http_server_name")
        self.assertEqual(snake_to_camel("my_server_name"), "myServerName")

    def test_run_length(self):
        self.assertEqual(run_length_encode("aaabccdddd"), "3a1b2c4d")
        self.assertEqual(run_length_decode("3a1b2c4d"), "aaabccdddd")

    def test_roman(self):
        self.assertEqual(to_roman(1994), "MCMXCIV")
        self.assertEqual(from_roman("MCMXCIV"), 1994)
        for n in (1, 4, 9, 14, 40, 90, 400, 3999):
            self.assertEqual(from_roman(to_roman(n)), n)

    def test_number_words(self):
        self.assertEqual(number_to_words(0), "zero")
        self.assertEqual(number_to_words(21), "twenty-one")
        self.assertEqual(number_to_words(105), "one hundred and five")
        self.assertEqual(number_to_words(1250), "one thousand two hundred and fifty")
        self.assertEqual(number_to_words(2_000_000), "two million")

    def test_misc_helpers(self):
        self.assertEqual(mask_string("1234567890", 4), "******7890")
        self.assertEqual(flatten([1, [2, [3, (4, 5)]], 6]), [1, 2, 3, 4, 5, 6])
        self.assertEqual(dedupe([3, 1, 3, 2, 1]), [3, 1, 2])
        self.assertEqual(list(chunked([1, 2, 3, 4, 5], 2)), [[1, 2], [3, 4], [5]])
        self.assertEqual(truncate("abcdefghij", 6), "abc...")

    def test_password_tools(self):
        score, tips = password_strength("abc")
        self.assertLess(score, 3)
        self.assertTrue(tips)
        pw = generate_password(20, random.Random(7))
        self.assertEqual(len(pw), 20)
        self.assertEqual(password_strength(pw)[0], 5)


class TestDataStructures(unittest.TestCase):
    def test_linked_list(self):
        ll = LinkedList([1, 2, 3])
        ll.append(4)
        ll.prepend(0)
        self.assertEqual(ll.to_list(), [0, 1, 2, 3, 4])
        self.assertEqual(ll[2], 2)
        self.assertEqual(ll[-1], 4)
        self.assertTrue(ll.remove(2))
        self.assertFalse(ll.remove(99))
        ll.reverse()
        self.assertEqual(ll.to_list(), [4, 3, 1, 0])
        self.assertEqual(ll.pop_front(), 4)
        ll.insert(1, 99)
        self.assertEqual(ll.to_list(), [3, 99, 1, 0])
        self.assertEqual(ll.find_middle(), 1)
        ll.append(7)
        self.assertEqual(ll.to_list()[-1], 7)

    def test_doubly_linked_list(self):
        dl = DoublyLinkedList([1, 2, 3])
        dl.prepend(0)
        self.assertEqual(list(dl), [0, 1, 2, 3])
        self.assertEqual(list(reversed(dl)), [3, 2, 1, 0])
        self.assertEqual(dl.pop_back(), 3)
        self.assertEqual(dl.pop_front(), 0)
        self.assertEqual(len(dl), 2)

    def test_stack_queue(self):
        s = Stack([1, 2])
        s.push(3)
        self.assertEqual(s.pop(), 3)
        self.assertEqual(s.peek(), 2)
        with self.assertRaises(IndexError):
            Stack().pop()
        q = Queue([1, 2])
        q.enqueue(3)
        self.assertEqual(q.dequeue(), 1)
        self.assertEqual(len(q), 2)
        with self.assertRaises(IndexError):
            Queue().dequeue()

    def test_circular_buffer(self):
        cb = CircularBuffer(3)
        for i in range(5):
            cb.push(i)
        self.assertEqual(list(cb), [2, 3, 4])
        self.assertTrue(cb.is_full())
        self.assertEqual(cb.pop(), 2)
        self.assertEqual(len(cb), 2)

    def test_min_heap(self):
        h = MinHeap([5, 3, 8, 1, 9, 2])
        out = [h.pop() for _ in range(len(h))]
        self.assertEqual(out, [1, 2, 3, 5, 8, 9])
        hk = MinHeap([("a", 3), ("b", 1)], key=lambda t: t[1])
        self.assertEqual(hk.pop(), ("b", 1))

    def test_priority_queue_is_stable(self):
        pq: PriorityQueue[str] = PriorityQueue()
        pq.push("low", 5)
        pq.push("first", 1)
        pq.push("second", 1)
        self.assertEqual([pq.pop(), pq.pop(), pq.pop()], ["first", "second", "low"])

    def test_trie(self):
        t = Trie(["apple", "app", "apt", "bat"])
        self.assertTrue(t.contains("app"))
        self.assertFalse(t.contains("ap"))
        self.assertTrue(t.starts_with("ap"))
        self.assertEqual(t.count_prefix("ap"), 3)
        self.assertEqual(t.words_with_prefix("ap"), ["app", "apple", "apt"])
        self.assertTrue(t.delete("app"))
        self.assertFalse(t.contains("app"))
        self.assertTrue(t.contains("apple"))
        self.assertEqual(len(t), 3)

    def test_bst(self):
        bst: BinarySearchTree[int, str] = BinarySearchTree()
        for k in [50, 30, 70, 20, 40, 60, 80]:
            bst.put(k, str(k))
        self.assertEqual([k for k, _ in bst.inorder()], [20, 30, 40, 50, 60, 70, 80])
        self.assertEqual(bst.level_order(), [[50], [30, 70], [20, 40, 60, 80]])
        self.assertEqual(bst.height(), 3)
        self.assertEqual(bst.min_key(), 20)
        self.assertEqual(bst.max_key(), 80)
        self.assertTrue(bst.delete(50))
        self.assertNotIn(50, bst)
        self.assertEqual(len(bst), 6)
        self.assertEqual([k for k, _ in bst.inorder()], [20, 30, 40, 60, 70, 80])

    def test_avl_stays_balanced(self):
        tree: AVLTree[int, int] = AVLTree()
        for i in range(1, 200):
            tree.put(i, i * i)
        self.assertTrue(tree.is_balanced())
        self.assertLessEqual(tree.height(), 9)
        self.assertEqual(tree.get(100), 10000)
        for i in range(1, 100):
            self.assertTrue(tree.delete(i))
        self.assertTrue(tree.is_balanced())
        self.assertEqual(len(tree), 100)
        self.assertEqual([k for k, _ in tree.items()][:3], [100, 101, 102])

    def test_union_find(self):
        uf = UnionFind(6)
        uf.union(0, 1)
        uf.union(2, 3)
        uf.union(1, 3)
        self.assertTrue(uf.connected(0, 2))
        self.assertFalse(uf.connected(0, 5))
        self.assertEqual(uf.components, 3)
        self.assertEqual(uf.component_size(0), 4)

    def test_lru_cache(self):
        c: LRUCache[str, int] = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        c.put("c", 3)
        self.assertNotIn("b", c)
        self.assertEqual(c.keys(), ["a", "c"])
        self.assertAlmostEqual(c.hit_rate(), 1.0)

    def test_bloom_filter_has_no_false_negatives(self):
        bf = BloomFilter(500, 0.01)
        words = [f"word{i}" for i in range(300)]
        for w in words:
            bf.add(w)
        self.assertTrue(all(w in bf for w in words))

    def test_fenwick_and_segment_tree(self):
        values = [5, 3, 7, 9, 6, 4, 1, 2]
        ft = FenwickTree.from_list(values)
        self.assertEqual(ft.prefix_sum(3), 24)
        self.assertEqual(ft.range_sum(2, 5), 26)
        ft.add(2, 10)
        self.assertEqual(ft.range_sum(2, 5), 36)
        st = SegmentTree(values, min)
        self.assertEqual(st.query(0, 8), 1)
        self.assertEqual(st.query(0, 4), 3)
        st.update(1, 0)
        self.assertEqual(st.query(0, 4), 0)
        sums = SegmentTree(values, lambda a, b: a + b, 0)
        self.assertEqual(sums.query(2, 6), 26)

    def test_sparse_table(self):
        values = [5, 3, 7, 9, 6, 4, 1, 2]
        sp = SparseTable(values)
        for lo in range(len(values)):
            for hi in range(lo, len(values)):
                self.assertEqual(sp.query_min(lo, hi), min(values[lo : hi + 1]))

    def test_graph_container(self):
        g = Graph()
        g.add_edge("a", "b", 2)
        g.add_edge("b", "c", 3)
        self.assertEqual(sorted(g.neighbors("b")), ["a", "c"])
        self.assertEqual(g.degree("b"), 2)
        self.assertEqual(len(g.edges()), 2)
        g.remove_edge("a", "b")
        self.assertEqual(g.degree("a"), 0)

    def test_matrix(self):
        a = Matrix([[1, 2], [3, 4]])
        self.assertAlmostEqual(a.determinant(), -2.0)
        self.assertEqual(a.transpose().rows, [[1.0, 3.0], [2.0, 4.0]])
        prod = a * a.inverse()
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(prod.rows[i][j], 1.0 if i == j else 0.0)
        fib = Matrix([[1, 1], [1, 0]]).power(10)
        self.assertEqual(int(fib.rows[0][1]), 55)
        sol = Matrix([[2, 1], [1, 3]]).solve([5, 10])
        self.assertAlmostEqual(sol[0], 1.0)
        self.assertAlmostEqual(sol[1], 3.0)
        with self.assertRaises(ValueError):
            Matrix([[1, 2], [2, 4]]).inverse()

    def test_sorted_list_and_multiset(self):
        sl = SortedList([5, 1, 3])
        sl.add(2)
        self.assertEqual(list(sl), [1, 2, 3, 5])
        self.assertEqual(sl.count_less_than(3), 2)
        self.assertEqual(sl.range(2, 4), [2, 3])
        sl.remove(3)
        self.assertEqual(list(sl), [1, 2, 5])
        ms = MultiSet("mississippi")
        self.assertEqual(ms.count("s"), 4)
        self.assertEqual(len(ms), 11)
        ms.remove("s", 2)
        self.assertEqual(ms.count("s"), 2)
        self.assertEqual(ms.most_common(1)[0][0], "i")

    def test_event_emitter_and_rate_limiter(self):
        seen: List[Any] = []
        em = EventEmitter()
        em.on("x", seen.append)
        self.assertEqual(em.emit("x", 42), 1)
        self.assertEqual(seen, [42])
        now = [0.0]
        rl = RateLimiter(2, 10, clock=lambda: now[0])
        self.assertTrue(rl.allow())
        self.assertTrue(rl.allow())
        self.assertFalse(rl.allow())
        now[0] = 11
        self.assertTrue(rl.allow())

    def test_decorators(self):
        calls = []

        @memoize
        def square(x: int) -> int:
            calls.append(x)
            return x * x

        self.assertEqual(square(4), 16)
        self.assertEqual(square(4), 16)
        self.assertEqual(calls, [4])
        attempts = []

        @retry(times=3, exceptions=(ValueError,))
        def flaky() -> str:
            attempts.append(1)
            if len(attempts) < 3:
                raise ValueError("not yet")
            return "ok"

        self.assertEqual(flaky(), "ok")
        result, secs = timed(sum)([1, 2, 3])
        self.assertEqual(result, 6)
        self.assertGreaterEqual(secs, 0)


class TestSortingAndSearching(unittest.TestCase):
    def setUp(self):
        rng = random.Random(42)
        self.data = [rng.randint(-500, 500) for _ in range(300)]
        self.expected = sorted(self.data)

    def test_all_comparison_sorts(self):
        for fn in (bubble_sort, selection_sort, insertion_sort, shell_sort, merge_sort, quick_sort, heap_sort):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn(self.data), self.expected)

    def test_sorts_handle_edge_cases(self):
        for fn in (bubble_sort, selection_sort, insertion_sort, shell_sort, merge_sort, quick_sort, heap_sort):
            with self.subTest(fn=fn.__name__):
                self.assertEqual(fn([]), [])
                self.assertEqual(fn([1]), [1])
                self.assertEqual(fn([2, 2, 2]), [2, 2, 2])
                self.assertEqual(fn([3, 2, 1]), [1, 2, 3])

    def test_sort_with_key(self):
        words = ["pear", "fig", "banana", "kiwi"]
        self.assertEqual(merge_sort(words, key=len), ["fig", "pear", "kiwi", "banana"])

    def test_non_comparison_sorts(self):
        self.assertEqual(counting_sort(self.data), self.expected)
        positives = [abs(x) for x in self.data]
        self.assertEqual(radix_sort(positives), sorted(positives))
        floats = [x / 7 for x in self.data]
        self.assertEqual(bucket_sort(floats), sorted(floats))
        with self.assertRaises(ValueError):
            radix_sort([-1, 2])

    def test_inversions_and_selection(self):
        self.assertEqual(count_inversions([2, 4, 1, 3, 5]), 3)
        self.assertEqual(count_inversions([5, 4, 3, 2, 1]), 10)
        for k in (0, 10, 150, 299):
            self.assertEqual(quickselect(self.data, k), self.expected[k])
        self.assertEqual(median([3, 1, 2]), 2)
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
        self.assertTrue(is_sorted(self.expected))
        self.assertFalse(is_sorted(self.data))

    def test_searches(self):
        arr = sorted(set(self.data))
        for target in (arr[0], arr[len(arr) // 2], arr[-1]):
            self.assertEqual(arr[binary_search(arr, target)], target)
            self.assertEqual(arr[interpolation_search(arr, target)], target)
            self.assertEqual(arr[exponential_search(arr, target)], target)
        self.assertEqual(binary_search(arr, 10_000), -1)
        self.assertEqual(linear_search([4, 5, 6], 6), 2)
        dup = [1, 2, 2, 2, 3]
        self.assertEqual(lower_bound(dup, 2), 1)
        self.assertEqual(upper_bound(dup, 2), 4)

    def test_numeric_search(self):
        self.assertAlmostEqual(bisect_root(lambda x: x * x - 2, 0, 2), math.sqrt(2), places=8)
        self.assertAlmostEqual(newton_sqrt(144), 12.0)
        self.assertAlmostEqual(newton_sqrt(0.25), 0.5)
        self.assertAlmostEqual(ternary_search_max(lambda x: -(x - 3) ** 2, -10, 10), 3.0, places=6)

    def test_array_problems(self):
        self.assertEqual(two_sum([2, 7, 11, 15], 9), (0, 1))
        self.assertIsNone(two_sum([1, 2], 10))
        self.assertEqual(sorted(three_sum([-1, 0, 1, 2, -1, -4])), [(-1, -1, 2), (-1, 0, 1)])
        self.assertEqual(max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]), (6, 3, 6))
        self.assertEqual(sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3), [3, 3, 5, 5, 6, 7])
        self.assertEqual(interval_merge([(1, 3), (8, 10), (2, 6), (15, 18), (17, 20)]), [(1, 6), (8, 10), (15, 20)])
        self.assertEqual(meeting_rooms_needed([(0, 30), (5, 10), (15, 20)]), 2)


class TestGraphs(unittest.TestCase):
    def setUp(self):
        self.g = Graph()
        for u, v, w in [("A", "B", 4), ("A", "C", 2), ("B", "C", 1), ("B", "D", 5), ("C", "D", 8), ("C", "E", 10), ("D", "E", 2)]:
            self.g.add_edge(u, v, w)

    def test_traversals(self):
        self.assertEqual(bfs(self.g, "A")[0], "A")
        self.assertEqual(sorted(bfs(self.g, "A")), list("ABCDE"))
        self.assertEqual(sorted(dfs(self.g, "A")), list("ABCDE"))
        self.assertEqual(len(shortest_path_unweighted(self.g, "A", "E") or []), 3)

    def test_dijkstra(self):
        dist, prev = dijkstra(self.g, "A")
        self.assertEqual(dist["E"], 10)
        self.assertEqual(reconstruct_path(prev, "A", "E"), ["A", "C", "B", "D", "E"])
        self.assertEqual(dist["A"], 0)

    def test_bellman_ford_and_floyd(self):
        d = bellman_ford(self.g, "A")
        self.assertEqual(d["E"], 10)
        fw = floyd_warshall(self.g)
        self.assertEqual(fw["A"]["E"], 10)
        self.assertEqual(fw["E"]["A"], 10)
        neg = Graph(directed=True)
        neg.add_edge("x", "y", 1)
        neg.add_edge("y", "z", -3)
        neg.add_edge("z", "x", 1)
        with self.assertRaises(ValueError):
            bellman_ford(neg, "x")

    def test_mst(self):
        total_k, edges_k = kruskal_mst(self.g)
        total_p, edges_p = prim_mst(self.g, "A")
        self.assertEqual(total_k, total_p)
        self.assertEqual(total_k, 10)
        self.assertEqual(len(edges_k), 4)
        self.assertEqual(len(edges_p), 4)

    def test_topological_sort(self):
        dag = Graph(directed=True)
        for u, v in [("shirt", "tie"), ("tie", "jacket"), ("trousers", "shoes"), ("trousers", "belt"), ("belt", "jacket")]:
            dag.add_edge(u, v)
        order = topological_sort(dag)
        pos = {n: i for i, n in enumerate(order)}
        for u, v, _ in dag.edges():
            self.assertLess(pos[u], pos[v])
        dag.add_edge("jacket", "shirt")
        self.assertTrue(has_cycle_directed(dag))

    def test_components(self):
        g = Graph()
        g.add_edge(1, 2)
        g.add_edge(3, 4)
        g.add_node(5)
        comps = connected_components(g)
        self.assertEqual(sorted(sorted(c) for c in comps), [[1, 2], [3, 4], [5]])

    def test_scc(self):
        g = Graph(directed=True)
        for u, v in [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 4)]:
            g.add_edge(u, v)
        comps = sorted(sorted(c) for c in strongly_connected_components(g))
        self.assertEqual(comps, [[1, 2, 3], [4, 5]])

    def test_bipartite(self):
        sq = Graph()
        for u, v in [(1, 2), (2, 3), (3, 4), (4, 1)]:
            sq.add_edge(u, v)
        self.assertTrue(is_bipartite(sq))
        sq.add_edge(1, 3)
        self.assertFalse(is_bipartite(sq))

    def test_grids(self):
        maze = ["S.#.", "..#.", "...G"]
        self.assertEqual(grid_shortest_path(maze, (0, 0), (2, 3)), 5)
        path = astar_grid(maze, (0, 0), (2, 3))
        self.assertIsNotNone(path)
        self.assertEqual(len(path) - 1, 5)
        self.assertEqual(grid_shortest_path(["S#G"], (0, 0), (0, 2)), -1)
        self.assertEqual(count_islands([[1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 0]]), 3)


class TestDynamicProgramming(unittest.TestCase):
    def test_fibonacci(self):
        self.assertEqual([fibonacci(i) for i in range(10)], [0, 1, 1, 2, 3, 5, 8, 13, 21, 34])
        self.assertEqual(fibonacci(100), 354224848179261915075)

    def test_subsequence_problems(self):
        self.assertEqual(len(lcs("AGGTAB", "GXTXAYB")), 4)
        self.assertEqual(longest_common_substring("abcdxyz", "xyzabcd"), "abcd")
        self.assertEqual(len(lis([10, 9, 2, 5, 3, 7, 101, 18])), 4)
        self.assertEqual(longest_palindromic_substring("babad") in ("bab", "aba"), True)
        self.assertEqual(manacher("forgeeksskeegfor"), "geeksskeeg")

    def test_knapsack_and_coins(self):
        best, items = knapsack_01([1, 3, 4, 5], [1, 4, 5, 7], 7)
        self.assertEqual(best, 9)
        self.assertEqual(sum([1, 3, 4, 5][i] for i in items) <= 7, True)
        self.assertEqual(coin_change_min([1, 2, 5], 11), 3)
        self.assertEqual(coin_change_min([2], 3), -1)
        self.assertEqual(coin_change_ways([1, 2, 5], 5), 4)

    def test_edit_ops_and_chain(self):
        ops = edit_distance_ops("kitten", "sitting")
        self.assertEqual(len(ops), levenshtein("kitten", "sitting"))
        self.assertEqual(matrix_chain_order([10, 30, 5, 60]), 4500)

    def test_other_dp(self):
        self.assertTrue(partition_equal_subset([1, 5, 11, 5]))
        self.assertFalse(partition_equal_subset([1, 2, 3, 5]))
        self.assertTrue(word_break("applepenapple", ["apple", "pen"]))
        self.assertFalse(word_break("catsandog", ["cats", "dog", "sand", "and", "cat"]))
        self.assertEqual(pascal_triangle(5)[-1], [1, 4, 6, 4, 1])
        self.assertEqual([catalan(i) for i in range(6)], [1, 1, 2, 5, 14, 42])
        self.assertEqual(subset_sum_count([1, 1, 2, 3], 4), 3)


class TestNumberTheory(unittest.TestCase):
    def test_gcd_lcm(self):
        self.assertEqual(gcd(48, 18), 6)
        self.assertEqual(lcm(4, 6), 12)
        g, x, y = extended_gcd(240, 46)
        self.assertEqual(g, 2)
        self.assertEqual(240 * x + 46 * y, 2)

    def test_modular(self):
        self.assertEqual(mod_pow(2, 100, 1_000_000_007), pow(2, 100, 1_000_000_007))
        self.assertEqual(mod_inverse(3, 11), 4)
        with self.assertRaises(ValueError):
            mod_inverse(2, 4)
        self.assertEqual(chinese_remainder([2, 3, 2], [3, 5, 7]), 23)

    def test_primes(self):
        self.assertEqual(sieve(30), [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
        self.assertTrue(is_prime(1_000_000_007))
        self.assertFalse(is_prime(1_000_000_007 * 3))
        self.assertTrue(is_prime(2) and not is_prime(1) and not is_prime(0))
        for n in range(2, 200):
            self.assertEqual(is_prime(n), n in set(sieve(200)))
        self.assertEqual(prime_factors(360), {2: 3, 3: 2, 5: 1})
        self.assertEqual(divisors(28), [1, 2, 4, 7, 14, 28])
        self.assertEqual(euler_totient(36), 12)
        self.assertEqual(perfect_numbers(500), [6, 28, 496])

    def test_misc_numbers(self):
        self.assertEqual(collatz_length(27), 111)
        self.assertEqual(digits_sum(-12345), 15)
        self.assertEqual(to_base(255, 16), "ff")
        self.assertEqual(to_base(-5, 2), "-101")
        self.assertTrue(luhn_valid("4539 1488 0343 6467"))
        self.assertFalse(luhn_valid("4539 1488 0343 6468"))


class TestStringAlgorithms(unittest.TestCase):
    def test_pattern_search(self):
        text = "abracadabra abracadabra"
        expected = [m.start() for m in re.finditer("(?=abra)", text)]
        self.assertEqual(kmp_search(text, "abra"), expected)
        self.assertEqual(rabin_karp(text, "abra"), expected)
        self.assertEqual(kmp_search("aaaa", "aa"), [0, 1, 2])
        self.assertEqual(rabin_karp("hello", "xyz"), [])

    def test_z_and_suffix(self):
        self.assertEqual(z_function("aabxaab"), [7, 1, 0, 0, 3, 1, 0])
        self.assertEqual(suffix_array("banana"), [5, 3, 1, 0, 4, 2])

    def test_huffman(self):
        text = "this is an example of a huffman tree"
        bits, codes = huffman_encode(text)
        self.assertEqual(huffman_decode(bits, codes), text)
        self.assertLess(len(bits), len(text) * 8)
        self.assertEqual(huffman_codes("aaaa"), {"a": "0"})

    def test_base64_matches_stdlib(self):
        import base64

        for data in (b"", b"f", b"fo", b"foo", b"foobar", bytes(range(256))):
            self.assertEqual(base64_encode(data), base64.b64encode(data).decode())

    def test_brackets_and_expressions(self):
        self.assertTrue(balanced_brackets("{[()]}"))
        self.assertFalse(balanced_brackets("{[(])}"))
        self.assertEqual(evaluate_expression("3 + 4 * 2 / (1 - 5) ^ 2 ^ 3"), 3.0001220703125)
        self.assertEqual(evaluate_expression("-3 + 5"), 2)
        self.assertEqual(evaluate_expression("(2 + 3) * 4"), 20)
        with self.assertRaises(ZeroDivisionError):
            evaluate_expression("1 / 0")
        with self.assertRaises(ValueError):
            evaluate_expression("(1 + 2")


class TestPuzzles(unittest.TestCase):
    def test_combinatorics(self):
        self.assertEqual(len(permutations_list([1, 2, 3, 4])), 24)
        self.assertEqual(len({tuple(p) for p in permutations_list([1, 2, 3, 4])}), 24)
        self.assertEqual(combinations_list([1, 2, 3, 4], 2), [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]])
        self.assertEqual(len(power_set([1, 2, 3])), 8)
        a = [1, 2, 3]
        self.assertTrue(next_permutation(a))
        self.assertEqual(a, [1, 3, 2])
        b = [3, 2, 1]
        self.assertFalse(next_permutation(b))
        self.assertEqual(b, [1, 2, 3])
        self.assertEqual(sorted(generate_parentheses(3)), sorted(["((()))", "(()())", "(())()", "()(())", "()()()"]))
        self.assertEqual(gray_code(2), [0, 1, 3, 2])

    def test_n_queens(self):
        self.assertEqual(len(n_queens(4)), 2)
        self.assertEqual(len(n_queens(6)), 4)
        self.assertEqual(len(n_queens(8)), 92)

    def test_sudoku(self):
        puzzle = [
            "530070000", "600195000", "098000060",
            "800060003", "400803001", "700020006",
            "060000280", "000419005", "000080079",
        ]
        board = [[int(c) for c in row] for row in puzzle]
        self.assertTrue(solve_sudoku(board))
        for i in range(9):
            self.assertEqual(sorted(board[i]), list(range(1, 10)))
            self.assertEqual(sorted(board[r][i] for r in range(9)), list(range(1, 10)))
        self.assertEqual(board[0], [5, 3, 4, 6, 7, 8, 9, 1, 2])

    def test_misc_puzzles(self):
        moves = tower_of_hanoi(4)
        self.assertEqual(len(moves), 15)
        glider = {(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)}
        state = glider
        for _ in range(4):
            state = game_of_life_step(state)
        self.assertEqual(state, {(r + 1, c + 1) for r, c in glider})
        self.assertEqual(spiral_matrix(3), [[1, 2, 3], [8, 9, 4], [7, 6, 5]])
        self.assertEqual(rotate_matrix([[1, 2], [3, 4]]), [[3, 1], [4, 2]])
        self.assertAlmostEqual(monte_carlo_pi(50_000), math.pi, delta=0.05)
        bins = bin_packing_first_fit_decreasing([4, 8, 1, 4, 2, 1], 10)
        self.assertEqual(sum(len(b) for b in bins), 6)
        self.assertTrue(all(sum(b) <= 10 for b in bins))


class TestKenyanHelpers(unittest.TestCase):
    def test_phone_normalisation(self):
        for raw in ("0712345678", "+254712345678", "254712345678", "0712 345 678", "0712-345-678"):
            self.assertEqual(normalize_ke_phone(raw), "+254712345678")
        self.assertEqual(normalize_ke_phone("0112345678"), "+254112345678")
        for bad in ("12345", "0812345678", "07123456789", "abc"):
            with self.assertRaises(ValueError):
                normalize_ke_phone(bad)

    def test_pin_and_id(self):
        self.assertTrue(is_valid_kra_pin("A123456789Z"))
        self.assertTrue(is_valid_kra_pin("p051234567k"))
        self.assertFalse(is_valid_kra_pin("B123456789Z"))
        self.assertFalse(is_valid_kra_pin("A12345678Z"))
        self.assertTrue(is_valid_national_id("12345678"))
        self.assertFalse(is_valid_national_id("123"))

    def test_money(self):
        self.assertEqual(format_kes(1250000.5), "KES 1,250,000.50")
        self.assertEqual(format_kes("0.005"), "KES 0.01")
        self.assertEqual(parse_money("KES 1,250.50"), decimal.Decimal("1250.50"))
        self.assertEqual(vat_amount("10000"), decimal.Decimal("1600.00"))
        self.assertEqual(amount_in_words_kes("1050.50"), "one thousand and fifty shillings and fifty cents only")
        with self.assertRaises(ValueError):
            parse_money("no digits")

    def test_dates(self):
        self.assertEqual(parse_date("2026-12-07"), datetime.date(2026, 12, 7))
        self.assertEqual(parse_date("07/12/2026"), datetime.date(2026, 12, 7))
        self.assertEqual(parse_date("7 Dec 2026"), datetime.date(2026, 12, 7))
        with self.assertRaises(ValueError):
            parse_date("next tuesday")
        mon = datetime.date(2026, 12, 7)
        self.assertEqual(mon.weekday(), 0)
        self.assertEqual(business_days_between(mon, datetime.date(2026, 12, 14)), 5)
        self.assertEqual(add_business_days(mon, 5), datetime.date(2026, 12, 14))
        self.assertEqual(add_business_days(mon, 1, holidays=[datetime.date(2026, 12, 8)]), datetime.date(2026, 12, 9))
        self.assertEqual(add_business_days(datetime.date(2026, 12, 14), -5), mon)


class TestCaseManager(unittest.TestCase):
    def setUp(self):
        self.repo = CaseRepository(":memory:")
        self.client = self.repo.add_client("Test Client", phone="0700111222", email="t@example.com", kra_pin="a123456789b")
        self.matter = self.repo.add_matter(self.client.id, "Test matter", "High Court", "E1 of 2026", datetime.date(2026, 1, 5))

    def tearDown(self):
        self.repo.close()

    def test_client_validation(self):
        self.assertEqual(self.client.phone, "+254700111222")
        self.assertEqual(self.client.kra_pin, "A123456789B")
        with self.assertRaises(ValueError):
            self.repo.add_client("   ")
        with self.assertRaises(ValueError):
            self.repo.add_client("Bad Phone", phone="123")
        with self.assertRaises(ValueError):
            self.repo.add_client("Bad Pin", kra_pin="XYZ")
        with self.assertRaises(ValueError):
            self.repo.add_client("Bad Mail", email="nope")

    def test_client_crud(self):
        updated = self.repo.update_client(self.client.id, notes="VIP", phone="0711222333")
        self.assertEqual(updated.notes, "VIP")
        self.assertEqual(updated.phone, "+254711222333")
        self.assertEqual(len(self.repo.list_clients("test")), 1)
        self.assertEqual(self.repo.list_clients("zzz"), [])
        with self.assertRaises(ValueError):
            self.repo.update_client(self.client.id, bogus="x")
        with self.assertRaises(NotFound):
            self.repo.get_client(9999)
        self.repo.delete_client(self.client.id)
        self.assertEqual(self.repo.list_matters(), [])  # cascade delete

    def test_time_and_billing_math(self):
        self.repo.add_time(self.matter.id, 90, "Drafting", "15000", datetime.date(2026, 1, 6))
        self.repo.add_time(self.matter.id, 20, "Call", "15000", datetime.date(2026, 1, 7))
        entries = self.repo.list_time(self.matter.id)
        self.assertEqual(self.repo.entry_value(entries[0]), decimal.Decimal("22500.00"))
        self.assertEqual(self.repo.entry_value(entries[1]), decimal.Decimal("5000.00"))
        self.assertEqual(self.repo.unbilled_total(self.matter.id), decimal.Decimal("27500.00"))
        with self.assertRaises(ValueError):
            self.repo.add_time(self.matter.id, 0, "zero", "100")

    def test_invoice_lifecycle(self):
        with self.assertRaises(ValueError):
            self.repo.create_invoice(self.matter.id)
        self.repo.add_time(self.matter.id, 60, "Work", "10000", datetime.date(2026, 1, 6))
        inv = self.repo.create_invoice(self.matter.id, datetime.date(2026, 2, 1))
        self.assertEqual(inv.number, "INV-2026-0001")
        self.assertEqual(inv.total, decimal.Decimal("11600.00"))
        self.assertEqual(self.repo.unbilled_total(self.matter.id), decimal.Decimal("0.00"))
        with self.assertRaises(ValueError):
            self.repo.set_invoice_status(inv.id, InvoiceStatus.PAID)  # draft cannot jump to paid
        self.repo.set_invoice_status(inv.id, InvoiceStatus.SENT)
        self.assertEqual(self.repo.outstanding_balance(), decimal.Decimal("11600.00"))
        self.repo.set_invoice_status(inv.id, InvoiceStatus.PAID)
        self.assertEqual(self.repo.outstanding_balance(), decimal.Decimal("0.00"))
        with self.assertRaises(ValueError):
            self.repo.set_invoice_status(inv.id, InvoiceStatus.VOID)

    def test_void_invoice_releases_time(self):
        self.repo.add_time(self.matter.id, 60, "Work", "10000", datetime.date(2026, 1, 6))
        inv = self.repo.create_invoice(self.matter.id, datetime.date(2026, 2, 1))
        self.repo.set_invoice_status(inv.id, InvoiceStatus.VOID)
        self.assertEqual(self.repo.unbilled_total(self.matter.id), decimal.Decimal("10000.00"))
        second = self.repo.create_invoice(self.matter.id, datetime.date(2026, 2, 2))
        self.assertEqual(second.number, "INV-2026-0002")

    def test_closed_matter_rejects_time(self):
        closed = self.repo.set_matter_status(self.matter.id, MatterStatus.CLOSED, datetime.date(2026, 6, 1))
        self.assertEqual(closed.closed_on, "2026-06-01")
        with self.assertRaises(ValueError):
            self.repo.add_time(self.matter.id, 30, "late", "100")
        reopened = self.repo.set_matter_status(self.matter.id, MatterStatus.OPEN)
        self.assertEqual(reopened.closed_on, "")

    def test_deadlines(self):
        today = datetime.date(2026, 12, 7)
        self.repo.add_deadline(self.matter.id, datetime.date(2026, 12, 1), "late one")
        d2 = self.repo.add_deadline(self.matter.id, datetime.date(2026, 12, 10), "soon")
        self.repo.add_deadline(self.matter.id, datetime.date(2027, 3, 1), "far away")
        self.assertEqual([d.description for d in self.repo.overdue_deadlines(today)], ["late one"])
        self.assertEqual([d.description for d in self.repo.upcoming_deadlines(14, today)], ["late one", "soon"])
        self.repo.complete_deadline(d2.id)
        self.assertEqual([d.description for d in self.repo.upcoming_deadlines(14, today)], ["late one"])
        with self.assertRaises(NotFound):
            self.repo.complete_deadline(9999)

    def test_reports_and_exports(self):
        self.repo.add_time(self.matter.id, 30, "Research, \"quoted\"", "12000", datetime.date(2026, 1, 6))
        summary = self.repo.matter_summary(self.matter.id)
        self.assertEqual(summary["hours"], 0.5)
        self.assertEqual(summary["time_value"], "KES 6,000.00")
        rows = list(csv.reader(io.StringIO(self.repo.export_time_csv(self.matter.id))))
        self.assertEqual(rows[0][0], "date")
        self.assertEqual(rows[1][2], 'Research, "quoted"')
        data = json.loads(self.repo.export_all_json())
        self.assertEqual(len(data["clients"]), 1)
        self.assertEqual(len(data["time_entries"]), 1)

    def test_invoice_text(self):
        self.repo.add_time(self.matter.id, 60, "Work", "10000", datetime.date(2026, 1, 6))
        inv = self.repo.create_invoice(self.matter.id, datetime.date(2026, 2, 1))
        text = render_invoice_text(self.repo, inv.id, "Sample & Co")
        self.assertIn("INV-2026-0001", text)
        self.assertIn("KES 11,600.00", text)
        self.assertIn("A123456789B", text)

    def test_demo_repository(self):
        demo = build_demo_repository()
        try:
            self.assertEqual(len(demo.list_clients()), 2)
            self.assertEqual(len(demo.list_matters()), 2)
            first = demo.list_matters(client_id=1)[0]
            self.assertEqual(demo.unbilled_total(first.id), decimal.Decimal("71250.00"))
        finally:
            demo.close()


# ===========================================================================
# SECTION 3E: COMMAND LINE ENTRY POINT
# ===========================================================================


def run_tests(verbosity: int = 1) -> int:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    for case in (
        TestText, TestDataStructures, TestSortingAndSearching, TestGraphs, TestDynamicProgramming,
        TestNumberTheory, TestStringAlgorithms, TestPuzzles, TestKenyanHelpers, TestCaseManager,
    ):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


def run_demo() -> None:
    print("== Algorithms ==")
    data = [64, 34, 25, 12, 22, 11, 90]
    print("merge_sort:", merge_sort(data))
    print("primes under 40:", sieve(40))
    print("fib(90):", fibonacci(90))
    print("lcs('AGGTAB', 'GXTXAYB'):", lcs("AGGTAB", "GXTXAYB"))
    print("8 queens solutions:", len(n_queens(8)))
    print("1250 in words:", number_to_words(1250))
    print()
    print("== Case manager demo ==")
    repo = build_demo_repository()
    try:
        for matter in repo.list_matters():
            summary = repo.matter_summary(matter.id)
            print(f"{summary['client']}: {summary['matter']} | {summary['hours']} h | unbilled {summary['unbilled']}")
        print()
        today = datetime.date(2026, 12, 7)
        print("Overdue:", [(d.due_date, d.description) for d in repo.overdue_deadlines(today)])
        print("Next 14 days:", [(d.due_date, d.description) for d in repo.upcoming_deadlines(14, today)])
        inv = repo.create_invoice(1, datetime.date(2026, 12, 7))
        print()
        print(render_invoice_text(repo, inv.id, "Sample Advocates"))
    finally:
        repo.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bigtoolkit", description=__doc__.splitlines()[1] if __doc__ else "")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("test", help="run the unit tests")
    sub.add_parser("demo", help="run a short demonstration")

    cases = sub.add_parser("cases", help="matter and billing manager")
    cases.add_argument("--db", default="cases.db", help="SQLite file (default: cases.db)")
    csub = cases.add_subparsers(dest="action", required=True)

    p = csub.add_parser("add-client")
    p.add_argument("name")
    p.add_argument("--phone", default="")
    p.add_argument("--email", default="")
    p.add_argument("--pin", default="")

    csub.add_parser("list-clients")

    p = csub.add_parser("add-matter")
    p.add_argument("client_id", type=int)
    p.add_argument("title")
    p.add_argument("--court", default="")
    p.add_argument("--case-number", default="")

    csub.add_parser("list-matters")

    p = csub.add_parser("log-time")
    p.add_argument("matter_id", type=int)
    p.add_argument("minutes", type=int)
    p.add_argument("description")
    p.add_argument("--rate", default="10000", help="hourly rate in KES")
    p.add_argument("--date", default="", help="defaults to today")

    p = csub.add_parser("deadline")
    p.add_argument("matter_id", type=int)
    p.add_argument("due", help="e.g. 2026-12-31 or 31/12/2026")
    p.add_argument("description")

    p = csub.add_parser("upcoming")
    p.add_argument("--days", type=int, default=14)

    p = csub.add_parser("invoice")
    p.add_argument("matter_id", type=int)
    p.add_argument("--firm", default="Your Firm Name")

    p = csub.add_parser("summary")
    p.add_argument("matter_id", type=int)

    p = csub.add_parser("export-csv")
    p.add_argument("matter_id", type=int)
    return parser


def run_cases(args: argparse.Namespace) -> int:
    with CaseRepository(args.db) as repo:
        try:
            if args.action == "add-client":
                c = repo.add_client(args.name, args.phone, args.email, args.pin)
                print(f"Added client {c.id}: {c.name}")
            elif args.action == "list-clients":
                for c in repo.list_clients():
                    print(f"{c.id:>4}  {c.name:<30} {c.phone:<15} {c.email}")
            elif args.action == "add-matter":
                m = repo.add_matter(args.client_id, args.title, args.court, args.case_number)
                print(f"Added matter {m.id}: {m.title}")
            elif args.action == "list-matters":
                for m in repo.list_matters():
                    print(f"{m.id:>4}  {m.status.value:<8} {m.title:<40} {m.case_number}")
            elif args.action == "log-time":
                when = parse_date(args.date) if args.date else None
                e = repo.add_time(args.matter_id, args.minutes, args.description, args.rate, when)
                print(f"Logged {e.minutes} min worth {format_kes(repo.entry_value(e))}")
            elif args.action == "deadline":
                d = repo.add_deadline(args.matter_id, parse_date(args.due), args.description)
                print(f"Deadline {d.id} set for {d.due_date}")
            elif args.action == "upcoming":
                for d in repo.upcoming_deadlines(args.days):
                    print(f"{d.due_date}  matter {d.matter_id}: {d.description}")
            elif args.action == "invoice":
                inv = repo.create_invoice(args.matter_id)
                print(render_invoice_text(repo, inv.id, args.firm))
            elif args.action == "summary":
                print(json.dumps(repo.matter_summary(args.matter_id), indent=2))
            elif args.action == "export-csv":
                sys.stdout.write(repo.export_time_csv(args.matter_id))
        except (ValueError, NotFound) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "test":
        return run_tests()
    if args.command == "demo":
        run_demo()
        return 0
    if args.command == "cases":
        return run_cases(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
