### Part A Summary : Skewness and Correlation
1 . The skewed data contain 12,400 raw rows  - became 11,960  clean rows .(400 duplicates and 40 impossible values). The hidden test"NA" matter because it made 240 weather values look present when they were missing .

2 . I split the data before computing any statistic so the test set is not leak .

3 . The order value is strongly skewed - about 10.6 raw and 0.67 after lop1p because  few huge baskets stretch the right tail . So, i decide to keep it in the Part C . 

4 . Distance being the strongest driver - as larger distance take longer time to deliver (r=0.78). THe rain adds about 6 minutes, so weather is a feature and include in ETA (Estimated time to arrival) but their is no statistically significant difference between cities . 

5 . Cancellations are far more common for cash on delivery (about 13.56%) . wallet , Card , UPI all havevery low and consistent cancellation rates (about 4.17 % and 5.00 %).
So the association is driven mainly by cash on delivery but its not sure that the reason of cancellation is cash on delivery or the paymnet mode . 

6 . The data size is so massive ( ~ 9,500 rows) , small difference , almost everything gets a tiny p-value(P-values measure how confident you are that a difference isn't zero. With nearly 10,000 rows, a statistical test acts like a high-powered microscope—it will flag a 1% or 2% difference as "highly significant" (p < 0.001), even if that difference barely matters in the real world.) . So , we can't use p-value to rank the features . Rather , we focus on  "Effective Size " that focus on - how strong the relationship actually is in practice . Ignores the sample size .
