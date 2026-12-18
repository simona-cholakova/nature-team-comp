from src.team import Node, Team

def build(n: int) -> Team:
    """Diamond: max(1, n//5) planners describe methods without answering; the remaining calls
       are plan-conditioned solvers spread evenly over the plans (L = n - planners - 1)."""
    assert n >= 3, "Diamond needs at least 1 planner + 1 solver + 1 manager"
    n_planners = max(1, n // 5)
    planners = [Node(f"plan{i}", "planner", seed_key=("planner", i),
                     params={"i_one_indexed": i + 1, "M": n_planners, "M_minus_one": n_planners - 1})
                for i in range(n_planners)]
    #planners are forbidden to answer, so they are not proposals; the solvers are
    solvers = [Node(f"solver{i}", "plan_solver", reads=[f"plan{i % n_planners}"], stage="generate",
                    seed_key=("solver", i))
               for i in range(n - n_planners - 1)]
    manager = Node("manager", "manager", reads=[s.id for s in solvers], final=True, seed_key=("manager", 0))
    return Team("diamond", n, planners + solvers + [manager], log_roles=["planner"])
