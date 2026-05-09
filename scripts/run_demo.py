from campusflow.analyze import run_analysis

if __name__ == "__main__":
    results = run_analysis("artifacts")
    print(results["metrics"].to_string(index=False))
