# Blackjack-v1 — environment reference

Source: [official documentation](https://gymnasium.farama.org/environments/toy_text/blackjack/); installed Gymnasium 1.2.0, `gymnasium.envs.toy_text.blackjack:BlackjackEnv`. Source SHA-256: `d9b75c5cd1e9c131e127679c26cf4ed248e50b1286892ff721f0a2d488b02edf`. Generated 2026-10-02. Default construction and seeded reset verified; training performance is not verified.

This is the default raw environment. Wrappers, constructor options, XML assets, and library upgrades may change layouts. The schema catalog records actual registered spaces; narrative below preserves the upstream version-pinned documentation. Observation bounds are not necessarily termination thresholds or reachable physical extrema.

## Registered runtime contract

```json
{
  "observation": {
    "type": "Tuple",
    "shape": [],
    "dtype": "None",
    "size": 3,
    "components": [
      {
        "type": "Discrete",
        "shape": [],
        "dtype": "int64",
        "size": 1,
        "n": 32,
        "start": 0
      },
      {
        "type": "Discrete",
        "shape": [],
        "dtype": "int64",
        "size": 1,
        "n": 11,
        "start": 0
      },
      {
        "type": "Discrete",
        "shape": [],
        "dtype": "int64",
        "size": 1,
        "n": 2,
        "start": 0
      }
    ]
  },
  "action": {
    "type": "Discrete",
    "shape": [],
    "dtype": "int64",
    "size": 1,
    "n": 2,
    "start": 0
  },
  "maxEpisodeSteps": null,
  "rewardThreshold": null,
  "registrationKwargs": {
    "sab": true,
    "natural": false
  },
  "constructorDefaults": {
    "render_mode": "None",
    "natural": "False",
    "sab": "False"
  }
}
```

Blackjack is a card game where the goal is to beat the dealer by obtaining cards
that sum to closer to 21 (without going over 21) than the dealers cards.

## Description
The game starts with the dealer having one face up and one face down card,
while the player has two face up cards. All cards are drawn from an infinite deck
(i.e. with replacement).

The card values are:
- Face cards (Jack, Queen, King) have a point value of 10.
- Aces can either count as 11 (called a 'usable ace') or 1.
- Numerical cards (2-10) have a value equal to their number.

The player has the sum of cards held. The player can request
additional cards (hit) until they decide to stop (stick) or exceed 21 (bust,
immediate loss).

After the player sticks, the dealer reveals their facedown card, and draws cards
until their sum is 17 or greater. If the dealer goes bust, the player wins.

If neither the player nor the dealer busts, the outcome (win, lose, draw) is
decided by whose sum is closer to 21.

This environment corresponds to the version of the blackjack problem
described in Example 5.1 in Reinforcement Learning: An Introduction
by Sutton and Barto [<a href="#blackjack_ref">1</a>].

## Action Space
The action shape is `(1,)` in the range `{0, 1}` indicating
whether to stick or hit.

- 0: Stick
- 1: Hit

## Observation Space
The observation consists of a 3-tuple containing: the player's current sum,
the value of the dealer's one showing card (1-10 where 1 is ace),
and whether the player holds a usable ace (0 or 1).

The observation is returned as `(int(), int(), int())`.

## Starting State
The starting state is initialised with the following values.

| Observation               | Values         |
|---------------------------|----------------|
| Player current sum        |  4, 5, ..., 21 |
| Dealer showing card value |  1, 2, ..., 10 |
| Usable Ace                |  0, 1          |

## Rewards
- win game: +1
- lose game: -1
- draw game: 0
- win game with natural blackjack:
+1.5 (if <a href="#nat">natural</a> is True)
+1 (if <a href="#nat">natural</a> is False)

## Episode End
The episode ends if the following happens:

- Termination:
1. The player hits and the sum of hand exceeds 21.
2. The player sticks.

An ace will always be counted as usable (11) unless it busts the player.

## Information

No additional information is returned.

## Arguments

```python
import gymnasium as gym
gym.make('Blackjack-v1', natural=False, sab=False)
```

<a id="nat"></a>`natural=False`: Whether to give an additional reward for
starting with a natural blackjack, i.e. starting with an ace and ten (sum is 21).

<a id="sab"></a>`sab=False`: Whether to follow the exact rules outlined in the book by
Sutton and Barto. If `sab` is `True`, the keyword argument `natural` will be ignored.
If the player achieves a natural blackjack and the dealer does not, the player
will win (i.e. get a reward of +1). The reverse rule does not apply.
If both the player and the dealer get a natural, it will be a draw (i.e. reward 0).

## References
<a id="blackjack_ref"></a>[1] R. Sutton and A. Barto, “Reinforcement Learning:
An Introduction” 2020. [Online]. Available: [http://www.incompleteideas.net/book/RLbook2020.pdf](http://www.incompleteideas.net/book/RLbook2020.pdf)

## Version History
* v1: Fix the natural handling in Blackjack
* v0: Initial version release

## Implementation details for reproducibility

The following version-pinned methods provide exact observation packing, reward math, info keys, reset sampling and termination logic when prose is abbreviated. Source is MIT licensed; see [LICENSE-Gymnasium.txt](LICENSE-Gymnasium.txt).

```python
def step(self, action):
        assert self.action_space.contains(action)
        if action:  # hit: add a card to players hand and return
            self.player.append(draw_card(self.np_random))
            if is_bust(self.player):
                terminated = True
                reward = -1.0
            else:
                terminated = False
                reward = 0.0
        else:  # stick: play out the dealers hand, and score
            terminated = True
            while sum_hand(self.dealer) < 17:
                self.dealer.append(draw_card(self.np_random))
            reward = cmp(score(self.player), score(self.dealer))
            if self.sab and is_natural(self.player) and not is_natural(self.dealer):
                # Player automatically wins. Rules consistent with S&B
                reward = 1.0
            elif (
                not self.sab
                and self.natural
                and is_natural(self.player)
                and reward == 1.0
            ):
                # Natural gives extra points, but doesn't autowin. Legacy implementation
                reward = 1.5

        if self.render_mode == "human":
            self.render()
        # truncation=False as the time limit is handled by the `TimeLimit` wrapper added during `make`
        return self._get_obs(), reward, terminated, False, {}

def _get_obs(self):
        return (sum_hand(self.player), self.dealer[0], usable_ace(self.player))

def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ):
        super().reset(seed=seed)
        self.dealer = draw_hand(self.np_random)
        self.player = draw_hand(self.np_random)

        _, dealer_card_value, _ = self._get_obs()

        suits = ["C", "D", "H", "S"]
        self.dealer_top_card_suit = self.np_random.choice(suits)

        if dealer_card_value == 1:
            self.dealer_top_card_value_str = "A"
        elif dealer_card_value == 10:
            self.dealer_top_card_value_str = self.np_random.choice(["J", "Q", "K"])
        else:
            self.dealer_top_card_value_str = str(dealer_card_value)

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), {}
```
