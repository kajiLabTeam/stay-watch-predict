module github.com/kajiLabTeam/stay-watch-predict/cmd/backtest

go 1.27

require (
	github.com/go-sql-driver/mysql v1.11.0
	github.com/kajiLabTeam/stay-watch-predict v0.0.0
)

require filippo.io/edwards25519 v1.2.0 // indirect

replace github.com/kajiLabTeam/stay-watch-predict => ../..
