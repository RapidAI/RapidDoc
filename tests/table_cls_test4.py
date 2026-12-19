from rapid_doc.model.table.rapid_table_self.table_cls import TableCls

table_cls = TableCls()

cls, elasp = table_cls([r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_11.png',
                        r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_12.png',
                          r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_13.png',
                          r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_17.png',
                        ])
# cls, elasp = table_cls([r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_12.png',])
# cls, elasp = table_cls(r'D:\CodeProjects\doc\RapidAI\RapidDoc\demo\images\table_11.png')
print(cls, elasp)
