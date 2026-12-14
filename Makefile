.PHONY: help check fmt fmt-check lint test doc verify run redis-up redis-down

help: ## 利用可能なコマンド一覧を表示
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

check: ## ワークスペース全体を cargo check
	cargo check --workspace --all-targets

fmt: ## rustfmt でコードを自動整形
	cargo fmt --all

fmt-check: ## フォーマット差分を検査
	cargo fmt --all -- --check

lint: ## Clippy を警告エラー扱いで実行
	cargo clippy --workspace --all-targets -- -D warnings

test: ## 全クレートの単体テストを実行
	cargo test --workspace

doc: ## rustdoc ビルドを警告エラー扱いで検査
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

verify: fmt-check lint test doc ## AI・人間共通の品質検証ゲートを一括実行

run: ## asciikai-app を起動
	cargo run -p asciikai-app

redis-up: ## ローカル開発用 Redis を起動
	docker compose up -d redis

redis-down: ## ローカル開発用 Redis を停止
	docker compose down
