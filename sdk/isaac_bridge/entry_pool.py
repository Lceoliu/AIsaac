def build_id(obs):
    return tuple(sorted((int(x['id']), int(x['count'])) for x in obs.inv))
