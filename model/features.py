# features from player + ball positions, shared by data.ipynb and tracker/live.py

import numpy as np
import pandas as pd

GOAL_WIDTH = 7.32
BOX_LENGTH = 16.5
BOX_HALF_WIDTH = 20.16


def to_array(lists, width):
    arr = np.full((len(lists), width), np.nan, dtype=np.float32)
    for i, v in enumerate(lists):
        n = min(len(v), width)
        arr[i, :n] = v[:n]
    return arr


def build_features(frames, home_attacks_right, matches, max_players=14):
    length = frames.match_id.map(matches.set_index("match_id").pitch_length).to_numpy(np.float32)
    goal_x = length / 2
    sides = frames[["match_id", "period"]].merge(home_attacks_right.reset_index(), how="left")
    home_right = sides.home_attacks_right.to_numpy(bool)

    pos = {}
    for side in ["home", "away"]:
        gk = frames[f"{side}_gk"].map(lambda v: np.asarray(v, np.float32))
        pos[side] = {
            "x": to_array(frames[f"{side}_x"], max_players),
            "y": to_array(frames[f"{side}_y"], max_players),
            "gk": to_array(gk, max_players) == 1,
        }

    parts = []
    for side, other in [("home", "away"), ("away", "home")]:
        attacks_right = home_right if side == "home" else ~home_right
        flip = np.where(attacks_right, 1, -1).astype(np.float32)

        att = {"x": pos[side]["x"] * flip[:, None], "y": pos[side]["y"] * flip[:, None], "gk": pos[side]["gk"]}
        opp = {"x": pos[other]["x"] * flip[:, None], "y": pos[other]["y"] * flip[:, None], "gk": pos[other]["gk"]}
        ball_x = frames.ball_x.to_numpy(np.float32) * flip
        ball_y = frames.ball_y.to_numpy(np.float32) * flip

        f = pd.DataFrame({
            "match_id": frames.match_id.to_numpy(),
            "period": frames.period.to_numpy(),
            "second": frames.second.to_numpy(),
            "t": frames.t.to_numpy(),
            "live": frames.live.to_numpy(),
            "is_home": side == "home",
        })

        f["ball_x"] = ball_x
        f["ball_y"] = ball_y
        f["ball_z"] = frames.ball_z.to_numpy(np.float32)
        f["ball_missing"] = np.isnan(ball_x)
        f["ball_dist_goal"] = np.hypot(goal_x - ball_x, ball_y)
        post1 = np.arctan2(GOAL_WIDTH / 2 - ball_y, goal_x - ball_x)
        post2 = np.arctan2(-GOAL_WIDTH / 2 - ball_y, goal_x - ball_x)
        f["ball_goal_angle"] = np.abs(post1 - post2)  # how much of the goal you can see

        for name, team in [("att", att), ("def", opp)]:
            x, y = team["x"], team["y"]
            outfield_x = np.where(team["gk"], np.nan, x)
            dist_to_ball = np.hypot(x - ball_x[:, None], y - ball_y[:, None])

            f[f"{name}_n"] = (~np.isnan(x)).sum(axis=1)
            f[f"{name}_cx"] = np.nanmean(x, axis=1)
            f[f"{name}_cy"] = np.nanmean(y, axis=1)
            f[f"{name}_sx"] = np.nanstd(x, axis=1)
            f[f"{name}_sy"] = np.nanstd(y, axis=1)
            f[f"{name}_max_x"] = np.nanmax(outfield_x, axis=1)
            f[f"{name}_min_x"] = np.nanmin(outfield_x, axis=1)
            f[f"{name}_closest_ball"] = np.nanmin(dist_to_ball, axis=1)
            f[f"{name}_within5_ball"] = (dist_to_ball < 5).sum(axis=1)
            f[f"{name}_within10_ball"] = (dist_to_ball < 10).sum(axis=1)
            f[f"{name}_in_box"] = ((x > goal_x[:, None] - BOX_LENGTH) & (np.abs(y) < BOX_HALF_WIDTH)).sum(axis=1)
            f[f"{name}_final_third"] = (x > length[:, None] / 6).sum(axis=1)

        f["def_goalside_of_ball"] = (opp["x"] > ball_x[:, None]).sum(axis=1)
        f["poss_proxy"] = f.def_closest_ball - f.att_closest_ball  # positive = we're closer to the ball
        f["def_gk_x"] = np.nanmax(np.where(opp["gk"], opp["x"], np.nan), axis=1)
        f["def_gk_off_line"] = goal_x - f.def_gk_x
        f["att_def_line_gap"] = f.def_max_x - f.att_max_x  # positive = nobody past their last defender
        f["def_compactness"] = f.def_max_x - f.def_min_x
        parts.append(f)

    df = pd.concat(parts, ignore_index=True)

    # movement since the last second
    df = df.sort_values(["match_id", "is_home", "period", "second"], ignore_index=True)
    groups = df.groupby(["match_id", "is_home", "period"])
    one_sec_apart = groups.second.diff() == 1
    for col in ["ball_x", "ball_y", "att_cx", "def_cx", "att_cy", "def_cy"]:
        df[f"d_{col}"] = groups[col].diff().where(one_sec_apart)
    df["ball_speed"] = np.hypot(df.d_ball_x, df.d_ball_y)
    df["ball_missing"] = df.ball_missing.astype(np.int8)
    return df


MEMORY = ["ball_x", "ball_y", "ball_dist_goal", "att_cx", "def_cx", "poss_proxy", "att_in_box", "def_in_box",
          "att_final_third", "def_goalside_of_ball", "att_def_line_gap", "att_closest_ball", "def_closest_ball"]


def add_memory(df):
    # averages over the last 5 and 15 seconds + where the ball was last seen. only looks back
    # df has to be sorted by match, team, period, second (build_features does that)
    groups = df.groupby(["match_id", "is_home", "period"], sort=False)
    new = {}
    for w in (5, 15):
        rolled = groups[MEMORY].rolling(w, min_periods=1).mean().reset_index(drop=True)
        for c in MEMORY:
            new[f"{c}_avg{w}"] = rolled[c].to_numpy()
    new["ball_last_x"] = groups.ball_x.ffill().to_numpy()
    new["ball_last_y"] = groups.ball_y.ffill().to_numpy()
    last_seen = df.second.where(df.ball_missing == 0).groupby([df.match_id, df.is_home, df.period]).ffill()
    new["secs_since_ball"] = (df.second - last_seen).to_numpy()
    return pd.concat([df, pd.DataFrame(new)], axis=1)
